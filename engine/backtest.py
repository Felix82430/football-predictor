"""
无未来函数历史滚动回测引擎（用于第一周试运营前的底盘验准）
严格按照比赛日期滚动：预测某轮比赛时，模型【只允许看到开赛日前一天的历史数据】，
杜绝任何“事后诸葛亮”作弊，并直接与当时真实主流机构收市赔率做对照。
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List

import httpx
import pandas as pd

from config import (
    CACHE_DIR,
    LEAGUES,
    MODEL_VERSION,
    V30_ANCHOR_WEIGHT_TOP5,
    V30_ANCHOR_WEIGHT_UCL_CROSS,
    V30_ANCHOR_WEIGHT_UCL_TOP5,
    load_settings,
)
from data_sources.espn_client import ESPN_BASE, _parse_espn_odds
from data_sources.football_data_client import load_all_top5_history, load_league_history
from data_sources.team_names import normalize_team_name, to_cn_name
from database import now_iso, save_backtest_run
from engine.dixon_coles import DixonColesModel, build_score_matrix
from engine.elo_rating import compute_elo_ratings, elo_to_expected_goals
from engine.market_math import invert_market_to_expected_goals, power_devig
from engine.predictor import compute_traffic_light


def _fetch_ucl_finished_history(lookback_days: int = 55) -> List[Dict[str, Any]]:
    """
    0成本拉取 ESPN 欧冠历史已完场赛果（带本地 24 小时缓存，避免反复请求）。
    仅扫描周二/周三/周四欧冠比赛日，支持近 45~60 天 4 轮完整 72 场欧冠无作弊回测。
    """
    cache_path = CACHE_DIR / f"ucl_backtest_cache_{lookback_days}d.json"
    if cache_path.exists():
        age_sec = (datetime.now(timezone.utc) - datetime.fromtimestamp(cache_path.stat().st_mtime, timezone.utc)).total_seconds()
        if age_sec < 86400:
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    end_d = date.today() - timedelta(days=1)
    start_d = end_d - timedelta(days=max(lookback_days, 52))
    seen: set[str] = set()
    rows: List[Dict[str, Any]] = []

    try:
        with httpx.Client(timeout=10.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as cli:
            cur = start_d
            while cur <= end_d:
                if cur.weekday() in (1, 2, 3):  # 欧冠小组/联赛阶段比赛日（周二~周四）
                    ds = cur.strftime("%Y%m%d")
                    try:
                        r = cli.get(f"{ESPN_BASE}/uefa.champions/scoreboard?dates={ds}")
                        if r.status_code != 200:
                            cur += timedelta(days=1)
                            continue
                        for ev in r.json().get("events") or []:
                            eid = str(ev.get("id") or "")
                            if not eid or eid in seen:
                                continue
                            comp = (ev.get("competitions") or [{}])[0]
                            st = (comp.get("status") or {}).get("type") or {}
                            if not st.get("completed"):
                                continue
                            cs = comp.get("competitors") or []
                            h = next((c for c in cs if c.get("homeAway") == "home"), None)
                            a = next((c for c in cs if c.get("homeAway") == "away"), None)
                            if not h or not a:
                                continue
                            try:
                                hg = int(float(h.get("score")))
                                ag = int(float(a.get("score")))
                            except (TypeError, ValueError):
                                continue
                            seen.add(eid)
                            od = _parse_espn_odds(comp)
                            dt_str = str(ev.get("date") or comp.get("date") or "")[:10]
                            rows.append(
                                {
                                    "date": dt_str,
                                    "home_team": normalize_team_name((h.get("team") or {}).get("displayName") or ""),
                                    "away_team": normalize_team_name((a.get("team") or {}).get("displayName") or ""),
                                    "FTHG": hg,
                                    "FTAG": ag,
                                    "OddsH": od.get("home_odds"),
                                    "OddsD": od.get("draw_odds"),
                                    "OddsA": od.get("away_odds"),
                                    "over_under_line": od.get("over_under_line"),
                                    "over_odds": od.get("over_odds"),
                                    "under_odds": od.get("under_odds"),
                                }
                            )
                    except Exception:
                        pass
                cur += timedelta(days=1)
    except Exception:
        return []

    rows.sort(key=lambda x: x["date"])
    if rows:
        try:
            cache_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return rows


def _brier_score(probs: tuple[float, float, float], actual: str) -> float:
    y = (1.0 if actual == "H" else 0.0, 1.0 if actual == "D" else 0.0, 1.0 if actual == "A" else 0.0)
    return sum((p - yi) ** 2 for p, yi in zip(probs, y))


def _log_loss(probs: tuple[float, float, float], actual: str) -> float:
    idx = {"H": 0, "D": 1, "A": 2}[actual]
    p = max(1e-6, min(1.0 - 1e-6, probs[idx]))
    return -math.log(p)


def run_rolling_backtest(
    leagues: List[str] | None = None,
    lookback_days: int = 45,
) -> Dict[str, Any]:
    """
    对五大联赛最近 lookback_days 天的已完场比赛执行严格滚动回测。
    每 7 天重新拟合一次模型（兼顾速度与真实每周更新节奏）。
    """
    settings = load_settings()
    xi = float(settings.get("dixon_coles_xi", 0.0065))
    target_leagues = leagues or ["UCL", "EPL", "LALIGA", "SERIEA", "BUNDESLIGA", "LIGUE1"]

    all_records: List[Dict[str, Any]] = []
    league_summaries: Dict[str, Dict[str, Any]] = {}
    date_min_seen = None
    date_max_seen = None

    # 1. ⭐ 欧冠独立无作弊滚动回测（使用每轮开球前一天之前的全欧 11 国联赛历史算实时 ELO，绝不偷看未来！）
    if "UCL" in target_leagues:
        ucl_rows = _fetch_ucl_finished_history(lookback_days=max(lookback_days, 52))
        if ucl_rows:
            euro_df = load_all_top5_history(include_euro_secondary=True)
            ucl_df = pd.DataFrame(ucl_rows)
            ucl_df["Date"] = pd.to_datetime(ucl_df["date"])
            ucl_df["week_bucket"] = ucl_df["Date"].dt.to_period("W")

            if date_min_seen is None or ucl_df["Date"].min() < date_min_seen:
                date_min_seen = ucl_df["Date"].min()
            if date_max_seen is None or ucl_df["Date"].max() > date_max_seen:
                date_max_seen = ucl_df["Date"].max()

            lg_hits = lg_top3 = lg_total = 0
            lg_brier = 0.0
            for _, week_grp in ucl_df.groupby("week_bucket"):
                cutoff = week_grp["Date"].min()
                train_euro = euro_df[euro_df["Date"] < cutoff] if not euro_df.empty else pd.DataFrame()
                elo_map = compute_elo_ratings(train_euro) if not train_euro.empty else {}

                for _, row in week_grp.iterrows():
                    home, away = str(row["home_team"]), str(row["away_team"])
                    has_h = home in elo_map
                    has_a = away in elo_map
                    h_elo = elo_map.get(home, 1460.0)
                    a_elo = elo_map.get(away, 1460.0)
                    lam_h, lam_a = elo_to_expected_goals(h_elo, a_elo)
                    raw_pred = build_score_matrix(lam_h, lam_a, rho=-0.06)

                    oh, od, oa = row.get("OddsH"), row.get("OddsD"), row.get("OddsA")
                    mkt_hit = None
                    mkt_probs = (None, None, None)
                    has_odds = pd.notna(oh) and pd.notna(od) and pd.notna(oa) and float(oh) > 1.0 and float(od) > 1.0 and float(oa) > 1.0
                    if has_odds:
                        oh_f, od_f, oa_f = float(oh), float(od), float(oa)
                        mkt_probs = power_devig(oh_f, od_f, oa_f)
                        mkt_eg = invert_market_to_expected_goals(
                            mkt_probs,
                            over_under_line=row.get("over_under_line") if pd.notna(row.get("over_under_line")) else None,
                            over_odds=row.get("over_odds") if pd.notna(row.get("over_odds")) else None,
                            under_odds=row.get("under_odds") if pd.notna(row.get("under_odds")) else None,
                        )
                        if mkt_eg:
                            anchor_w = V30_ANCHOR_WEIGHT_UCL_TOP5 if (has_h and has_a) else V30_ANCHOR_WEIGHT_UCL_CROSS
                            lam_h = round((lam_h ** (1.0 - anchor_w)) * (mkt_eg[0] ** anchor_w), 3)
                            lam_a = round((lam_a ** (1.0 - anchor_w)) * (mkt_eg[1] ** anchor_w), 3)

                    pred = build_score_matrix(lam_h, lam_a, rho=-0.06)
                    hg, ag = int(row["FTHG"]), int(row["FTAG"])
                    actual_score = f"{hg}-{ag}"
                    actual_out = "H" if hg > ag else ("D" if hg == ag else "A")
                    rec_out = pred["recommended_outcome"]
                    top3_list = [x["score"] for x in pred["top3_scores"]]
                    hit = 1 if rec_out == actual_out else 0
                    top3_hit = 1 if actual_score in top3_list else 0
                    probs = (pred["prob_home"], pred["prob_draw"], pred["prob_away"])
                    brier = _brier_score(probs, actual_out)
                    ll = _log_loss(probs, actual_out)
                    light, _ = compute_traffic_light(
                        probs,
                        mkt_probs,
                        has_strong_intel=False,
                        abnormal_odds_shift=False,
                        recommended_outcome=rec_out,
                        raw_probs=(raw_pred["prob_home"], raw_pred["prob_draw"], raw_pred["prob_away"]),
                    )
                    rec_odd = None
                    if has_odds:
                        oh_f, od_f, oa_f = float(oh), float(od), float(oa)
                        mkt_rec = min([("H", oh_f), ("D", od_f), ("A", oa_f)], key=lambda x: x[1])[0]
                        mkt_hit = 1 if mkt_rec == actual_out else 0
                        rec_odd = oh_f if rec_out == "H" else (od_f if rec_out == "D" else oa_f)
                    flat_profit = (round((rec_odd - 1.0) * 100.0, 1) if hit else -100.0) if rec_odd else None
                    ou25_hit = 1 if ((pred["over_25_prob"] >= 0.5) == ((hg + ag) >= 3)) else 0

                    lg_hits += hit
                    lg_top3 += top3_hit
                    lg_total += 1
                    lg_brier += brier
                    all_records.append(
                        {
                            "date": row["Date"].strftime("%Y-%m-%d"),
                            "league_code": "UCL",
                            "league_name": "欧冠",
                            "home_team": to_cn_name(home),
                            "away_team": to_cn_name(away),
                            "pred_outcome": rec_out,
                            "actual_outcome": actual_out,
                            "actual_score": actual_score,
                            "top3_scores": top3_list,
                            "prob_home": pred["prob_home"],
                            "prob_draw": pred["prob_draw"],
                            "prob_away": pred["prob_away"],
                            "traffic_light": light,
                            "rec_odds": round(rec_odd, 2) if rec_odd else None,
                            "flat_profit": flat_profit,
                            "ou25_hit": ou25_hit,
                            "hit": hit,
                            "top3_hit": top3_hit,
                            "mkt_hit": mkt_hit,
                            "brier": round(brier, 4),
                            "log_loss": round(ll, 4),
                        }
                    )

            if lg_total > 0:
                league_summaries["UCL"] = {
                    "league_code": "UCL",
                    "league_name": "欧冠",
                    "total": lg_total,
                    "outcome_acc": round(lg_hits / lg_total, 4),
                    "top3_acc": round(lg_top3 / lg_total, 4),
                    "brier": round(lg_brier / lg_total, 4),
                }

    # 2. 🌍 五大联赛无作弊滚动回测
    for lg in [x for x in target_leagues if x != "UCL"]:
        df = load_league_history(lg, include_prev_season=True)
        if df.empty or len(df) < 80:
            continue
        max_date = df["Date"].max()
        start_test_date = max_date - timedelta(days=lookback_days)
        test_df = df[df["Date"] >= start_test_date].copy()
        if test_df.empty:
            continue

        if date_min_seen is None or test_df["Date"].min() < date_min_seen:
            date_min_seen = test_df["Date"].min()
        if date_max_seen is None or test_df["Date"].max() > date_max_seen:
            date_max_seen = test_df["Date"].max()

        # 按周分批重训，严禁偷看未来数据
        test_df["week_bucket"] = test_df["Date"].dt.to_period("W")
        lg_hits = 0
        lg_top3 = 0
        lg_total = 0
        lg_brier = 0.0

        for _, week_grp in test_df.groupby("week_bucket"):
            cutoff = week_grp["Date"].min()
            train_df = df[df["Date"] < cutoff]
            if len(train_df) < 60:
                continue
            model = DixonColesModel(xi=xi).fit(train_df, ref_date=cutoff)
            if not model.is_fitted:
                continue

            for _, row in week_grp.iterrows():
                eg = model.predict_expected_goals(row["HomeTeam"], row["AwayTeam"])
                if not eg:
                    continue
                lam_h, lam_a = eg
                raw_pred = build_score_matrix(lam_h, lam_a, rho=model.rho)

                # v3.0 五大联赛同步使用历史真实赔率做市场贝叶斯锚定（无未来函数）
                mkt_hit = None
                mkt_probs = (None, None, None)
                rec_odd = None
                has_odds = pd.notna(row.get("OddsH")) and pd.notna(row.get("OddsD")) and pd.notna(row.get("OddsA"))
                if has_odds:
                    oh, od, oa = float(row["OddsH"]), float(row["OddsD"]), float(row["OddsA"])
                    if oh > 1.01 and od > 1.01 and oa > 1.01:
                        mkt_probs = power_devig(oh, od, oa)
                        ou_o = next((float(row[c]) for c in ("P>2.5", "Avg>2.5", "B365>2.5") if c in row and pd.notna(row[c]) and float(row[c]) > 1.01), None)
                        ou_u = next((float(row[c]) for c in ("P<2.5", "Avg<2.5", "B365<2.5") if c in row and pd.notna(row[c]) and float(row[c]) > 1.01), None)
                        mkt_eg = invert_market_to_expected_goals(
                            mkt_probs,
                            over_under_line=2.5 if (ou_o and ou_u) else None,
                            over_odds=ou_o,
                            under_odds=ou_u,
                        )
                        if mkt_eg:
                            w = V30_ANCHOR_WEIGHT_TOP5
                            lam_h = round((lam_h ** (1.0 - w)) * (mkt_eg[0] ** w), 3)
                            lam_a = round((lam_a ** (1.0 - w)) * (mkt_eg[1] ** w), 3)
                    else:
                        has_odds = False

                pred = build_score_matrix(lam_h, lam_a, rho=model.rho)
                hg, ag = int(row["FTHG"]), int(row["FTAG"])
                actual_score = f"{hg}-{ag}"
                actual_out = "H" if hg > ag else ("D" if hg == ag else "A")

                rec_out = pred["recommended_outcome"]
                top3_list = [x["score"] for x in pred["top3_scores"]]
                hit = 1 if rec_out == actual_out else 0
                top3_hit = 1 if actual_score in top3_list else 0
                probs = (pred["prob_home"], pred["prob_draw"], pred["prob_away"])
                brier = _brier_score(probs, actual_out)
                ll = _log_loss(probs, actual_out)
                light, _ = compute_traffic_light(
                    probs,
                    mkt_probs,
                    has_strong_intel=False,
                    abnormal_odds_shift=False,
                    recommended_outcome=rec_out,
                    raw_probs=(raw_pred["prob_home"], raw_pred["prob_draw"], raw_pred["prob_away"]),
                )

                if has_odds:
                    oh, od, oa = float(row["OddsH"]), float(row["OddsD"]), float(row["OddsA"])
                    mkt_rec = min([("H", oh), ("D", od), ("A", oa)], key=lambda x: x[1])[0]
                    mkt_hit = 1 if mkt_rec == actual_out else 0
                    rec_odd = oh if rec_out == "H" else (od if rec_out == "D" else oa)
                flat_profit = (round((rec_odd - 1.0) * 100.0, 1) if hit else -100.0) if rec_odd else None
                ou25_hit = 1 if ((pred["over_25_prob"] >= 0.5) == ((hg + ag) >= 3)) else 0

                lg_hits += hit
                lg_top3 += top3_hit
                lg_total += 1
                lg_brier += brier

                all_records.append(
                    {
                        "date": row["Date"].strftime("%Y-%m-%d"),
                        "league_code": lg,
                        "league_name": LEAGUES[lg]["name_zh"],
                        "home_team": to_cn_name(row["HomeTeam"]),
                        "away_team": to_cn_name(row["AwayTeam"]),
                        "pred_outcome": rec_out,
                        "actual_outcome": actual_out,
                        "actual_score": actual_score,
                        "top3_scores": top3_list,
                        "prob_home": pred["prob_home"],
                        "prob_draw": pred["prob_draw"],
                        "prob_away": pred["prob_away"],
                        "traffic_light": light,
                        "rec_odds": round(rec_odd, 2) if rec_odd else None,
                        "flat_profit": flat_profit,
                        "ou25_hit": ou25_hit,
                        "hit": hit,
                        "top3_hit": top3_hit,
                        "mkt_hit": mkt_hit,
                        "brier": round(brier, 4),
                        "log_loss": round(ll, 4),
                    }
                )

        if lg_total > 0:
            league_summaries[lg] = {
                "league_code": lg,
                "league_name": LEAGUES[lg]["name_zh"],
                "total": lg_total,
                "outcome_acc": round(lg_hits / lg_total, 4),
                "top3_acc": round(lg_top3 / lg_total, 4),
                "brier": round(lg_brier / lg_total, 4),
            }

    total = len(all_records)
    if total == 0:
        return {"error": "暂无足够历史数据完成回测"}

    outcome_acc = round(sum(r["hit"] for r in all_records) / total, 4)
    top3_acc = round(sum(r["top3_hit"] for r in all_records) / total, 4)
    avg_brier = round(sum(r["brier"] for r in all_records) / total, 4)
    avg_ll = round(sum(r["log_loss"] for r in all_records) / total, 4)

    mkt_rows = [r["mkt_hit"] for r in all_records if r["mkt_hit"] is not None]
    mkt_acc = round(sum(mkt_rows) / len(mkt_rows), 4) if mkt_rows else None
    ou25_acc = round(sum(r.get("ou25_hit", 0) for r in all_records) / total, 4)

    pft_rows = [r["flat_profit"] for r in all_records if r.get("flat_profit") is not None]
    flat_profit = round(sum(pft_rows), 1) if pft_rows else None
    flat_roi = round(sum(pft_rows) / (len(pft_rows) * 100.0) * 100.0, 1) if pft_rows else None

    light_breakdown = {}
    for lc in ("GREEN", "YELLOW", "RED"):
        sub = [r for r in all_records if r.get("traffic_light") == lc]
        if sub:
            sp = [r["flat_profit"] for r in sub if r.get("flat_profit") is not None]
            light_breakdown[lc] = {
                "total": len(sub),
                "hits": sum(r["hit"] for r in sub),
                "acc": round(sum(r["hit"] for r in sub) / len(sub), 4),
                "profit": round(sum(sp), 1) if sp else None,
                "roi": round(sum(sp) / (len(sp) * 100.0) * 100.0, 1) if sp else None,
            }

    date_from = date_min_seen.strftime("%Y-%m-%d") if date_min_seen else ""
    date_to = date_max_seen.strftime("%Y-%m-%d") if date_max_seen else ""

    details = {
        "model_version": MODEL_VERSION,
        "ou25_acc": ou25_acc,
        "flat_profit": flat_profit,
        "flat_roi": flat_roi,
        "light_breakdown": light_breakdown,
        "league_summaries": league_summaries,
        "recent_matches": sorted(all_records, key=lambda x: x["date"], reverse=True)[:40],
    }

    run_record = {
        "created_at": now_iso(),
        "league_scope": ",".join(target_leagues),
        "date_from": date_from,
        "date_to": date_to,
        "total_matches": total,
        "outcome_accuracy": outcome_acc,
        "top3_score_accuracy": top3_acc,
        "brier_score": avg_brier,
        "log_loss": avg_ll,
        "market_accuracy": mkt_acc,
        "details_json": json.dumps(details, ensure_ascii=False),
    }
    save_backtest_run(run_record)
    return {**run_record, "details": details}
