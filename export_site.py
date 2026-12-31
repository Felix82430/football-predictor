"""
手机直看云端静态站生成器（GitHub Pages 0成本自动发布）
将数据库中的赛程、按把握度排序的预测、体彩五大玩法、5×5比分热力图、
盘口走势快照、自媒体草稿、每日赛后复盘（含星级分层/CLV）及历史滚动回测
一键打包为 docs/data.json + 手机竖屏深度适配的 docs/index.html。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

from config import (
    AUDIT_END_DATE,
    AUDIT_START_DATE,
    BASE_DIR,
    CBA_SITE_URL,
    MODEL_VERSION,
    NBA_SITE_URL,
)
from database import (
    get_conn,
    get_latest_backtest,
    get_latest_prediction,
    get_odds_history,
    init_db,
    list_matches_with_predictions,
    list_reviews,
    list_tuning_lessons,
    save_parlay_snapshot,
)
from engine.predictor import compute_confidence_score
from engine.review_engine import summarize_review_performance
from engine.gpt_intel_officer import refresh_football_gpt_intel

DOCS_DIR = BASE_DIR / "docs"
BJT = timezone(timedelta(hours=8))


def _parse_json_safe(raw: Any, default: Any) -> Any:
    if not raw:
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


def _lock_upcoming_parlays(matches_out: list[Dict[str, Any]]) -> None:
    """将未来 30 小时内未开赛的推荐配串按比赛日提前锁进 parlay_snapshots 表，确保赛后严格核对原单"""
    now_utc = datetime.now(timezone.utc)
    by_day: Dict[str, list[Dict[str, Any]]] = {}
    for m in matches_out:
        if m.get("status") != "SCHEDULED" or not m.get("prediction"):
            continue
        try:
            kdt = datetime.fromisoformat(str(m["kickoff_utc"]).replace("Z", "+00:00"))
        except Exception:
            continue
        hours_left = (kdt - now_utc).total_seconds() / 3600.0
        if 0.2 <= hours_left <= 30.0:
            day = str(m.get("kickoff_bjt") or "")[:10]
            if day:
                by_day.setdefault(day, []).append(m)

    for day, items in by_day.items():
        cands = []
        for m in items:
            p = m["prediction"]
            conf = p.get("confidence") or {}
            t_note = str(p.get("traffic_note") or "")
            if p.get("traffic_light") == "RED" or ("看法" in t_note and "打架" in t_note):
                continue
            oh = m.get("odds_history") or []
            last_od = oh[-1] if oh else {}
            rec = p.get("recommended_outcome")
            rec_odd = {"H": last_od.get("home_odds"), "D": last_od.get("draw_odds"), "A": last_od.get("away_odds")}.get(rec)
            sc = float(conf.get("score") or 0)
            is_banker = bool(p.get("traffic_light") == "GREEN" and sc >= 75 and rec_odd and float(rec_odd) <= 1.55)
            is_trap = bool(conf.get("is_mid_home_trap"))
            cands.append({"m": m, "p": p, "sc": sc, "rec": rec, "rec_odd": float(rec_odd) if rec_odd else None, "is_banker": is_banker, "is_trap": is_trap})

        clean = [x for x in cands if x["rec_odd"] and x["rec_odd"] >= 1.18]
        clean.sort(
            key=lambda x: (
                1 if x["is_banker"] else 0,
                1 if (x["p"].get("traffic_light") == "GREEN" and not x["is_trap"]) else 0,
                1 if x["p"].get("traffic_light") == "GREEN" else 0,
                x["sc"],
            ),
            reverse=True,
        )
        greens = [x for x in clean if x["p"].get("traffic_light") == "GREEN"]

        def _save_straight(name: str, legs: list[Dict[str, Any]]) -> None:
            comb = 1.0
            out_legs = []
            for x in legs:
                comb *= x["rec_odd"]
                out_legs.append(
                    {
                        "match_id": x["m"]["match_id"],
                        "match": f"{x['m']['home_team_cn']} vs {x['m']['away_team_cn']}",
                        "league": x["m"]["league_name"],
                        "pick_code": x["rec"],
                        "pick_odds": round(x["rec_odd"], 3),
                        "conf": round(x["sc"], 1),
                    }
                )
            save_parlay_snapshot(day, name, "straight", out_legs, round(comb, 2))

        # v2.5 宁缺毋滥真稳胆池（绿灯 + ≥70分 + 赔率1.18~1.65 + 非中低赔主胜陷阱），不够场次当日宁可休战绝不硬凑！
        strict_bankers = [
            x for x in greens
            if x["sc"] >= 70.0 and 1.18 <= x["rec_odd"] <= 1.65 and not x["is_trap"]
        ]

        if len(strict_bankers) >= 2:
            _save_straight("稳健 2串1", strict_bankers[:2])
        if len(strict_bankers) >= 1:
            b1 = strict_bankers[0]
            v1 = next(
                (x for x in greens if x["m"]["match_id"] != b1["m"]["match_id"] and x["rec_odd"] >= 1.75 and x["sc"] >= 58.0 and not x["is_trap"]),
                None,
            )
            if v1:
                _save_straight("稳带搏 2串1", [b1, v1])
        if len(strict_bankers) >= 3:
            _save_straight("稳健 3串1", strict_bankers[:3])
        if len(clean) >= 4:
            _save_straight("高倍 4串1(娱乐)", (greens if len(greens) >= 4 else clean)[:4])

        sc_pool = []
        for x in cands:
            t3 = x["p"].get("top3_scores") or []
            if len(t3) >= 3:
                t3_sum = sum(float(s.get("prob") or 0) for s in t3[:3])
                tot_xg = float(x["p"].get("final_home_xg") or 0) + float(x["p"].get("final_away_xg") or 0)
                good = 1 if (0 < tot_xg <= 3.05 and t3_sum >= 0.28) else 0
                sc_pool.append((x, [s.get("score", "") for s in t3[:3]], t3_sum, good))
        sc_pool.sort(key=lambda t: (t[3], t[2]), reverse=True)
        if len(sc_pool) >= 2:
            out_sc = [
                {
                    "match_id": t[0]["m"]["match_id"],
                    "match": f"{t[0]['m']['home_team_cn']} vs {t[0]['m']['away_team_cn']}",
                    "league": t[0]["m"]["league_name"],
                    "top3": t[1],
                    "conf": round(t[0]["sc"], 1),
                }
                for t in sc_pool[:2]
            ]
            save_parlay_snapshot(day, "波胆2串1(3×3包围)", "score", out_sc, None)


def export_static_site() -> Dict[str, Any]:
    init_db()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    with get_conn() as conn:
        upcoming = conn.execute(
            "SELECT COUNT(*) FROM matches WHERE status='SCHEDULED' AND kickoff_utc >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-6 hours')"
        ).fetchone()[0]
        locked = conn.execute("SELECT COUNT(DISTINCT match_id) FROM predictions WHERE is_locked=1").fetchone()[0]
        snaps = conn.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0]

    # 导出全部进行中 + 全部未开赛赛程 + 最近 50 场已完场（彻底杜绝历史完场超过 120 场后把后续未开赛挤没！）
    live_rows = list_matches_with_predictions(league_code="ALL", status="LIVE", limit=50)
    sched_rows = list_matches_with_predictions(league_code="ALL", status="SCHEDULED", limit=200)
    fin_rows = list_matches_with_predictions(league_code="ALL", status="FINISHED", limit=50)
    seen_ids = set()
    raw_matches = []
    for m in live_rows + sched_rows + fin_rows:
        mid = m["match_id"]
        if mid not in seen_ids:
            seen_ids.add(mid)
            raw_matches.append(m)

    now_utc = datetime.now(timezone.utc)
    matches_out = []
    for m in raw_matches:
        mid = m["match_id"]
        pred = get_latest_prediction(mid)
        odds_hist = get_odds_history(mid)

        # 对已完场超过 2 天的历史场次精简前端不需展示的重型赛前字段（如 5x5 矩阵/长文），确保 data.json 长期轻巧秒开
        is_old_finished = False
        if m.get("status") == "FINISHED":
            try:
                kdt = datetime.fromisoformat(str(m["kickoff_utc"]).replace("Z", "+00:00"))
                is_old_finished = (now_utc - kdt).total_seconds() > 48 * 3600
            except Exception:
                pass

        pred_clean = None
        conf = None
        if pred:
            conf = compute_confidence_score(pred)
            lot_obj = _parse_json_safe(pred.get("lottery_json"), {})
            if is_old_finished and isinstance(lot_obj, dict):
                lot_obj = {k: v for k, v in lot_obj.items() if k != "heatmap_5x5"}
            pred_clean = {
                "id": pred["id"],
                "stage": pred["stage"],
                "is_locked": bool(pred["is_locked"]),
                "created_at": pred["created_at"],
                "base_home_xg": pred["base_home_xg"],
                "base_away_xg": pred["base_away_xg"],
                "base_prob_home": pred["base_prob_home"],
                "base_prob_draw": pred["base_prob_draw"],
                "base_prob_away": pred["base_prob_away"],
                "final_home_xg": pred["final_home_xg"],
                "final_away_xg": pred["final_away_xg"],
                "final_prob_home": pred["final_prob_home"],
                "final_prob_draw": pred["final_prob_draw"],
                "final_prob_away": pred["final_prob_away"],
                "recommended_outcome": pred["recommended_outcome"],
                "top3_scores": _parse_json_safe(pred.get("top3_scores_json"), []),
                "over_25_prob": pred.get("over_25_prob"),
                "btts_prob": pred.get("btts_prob"),
                "market_prob_home": pred.get("market_prob_home"),
                "market_prob_draw": pred.get("market_prob_draw"),
                "market_prob_away": pred.get("market_prob_away"),
                "traffic_light": pred.get("traffic_light"),
                "traffic_note": pred.get("traffic_note"),
                "odds_trend_note": pred.get("odds_trend_note"),
                "home_intel_delta": pred.get("home_intel_delta", 0.0),
                "away_intel_delta": pred.get("away_intel_delta", 0.0),
                "intel_items": [] if is_old_finished else _parse_json_safe(pred.get("intel_items_json"), []),
                "weather": {} if is_old_finished else _parse_json_safe(pred.get("weather_json"), {}),
                "referee": {} if is_old_finished else _parse_json_safe(pred.get("referee_json"), {}),
                "fatigue": {} if is_old_finished else _parse_json_safe(pred.get("fatigue_json"), {}),
                "lottery": lot_obj,
                "value_ev": {} if is_old_finished else _parse_json_safe(pred.get("value_ev_json"), {}),
                "news_injuries": {} if is_old_finished else _parse_json_safe(pred.get("news_injuries_json"), {}),
                "media_article": "" if is_old_finished else (pred.get("media_article") or ""),
                "confidence": conf,
            }

        trimmed_odds = (odds_hist[:1] + odds_hist[-2:]) if (is_old_finished and len(odds_hist) > 3) else odds_hist[-15:]
        matches_out.append(
            {
                "match_id": mid,
                "league_code": m["league_code"],
                "league_name": m["league_name"],
                "home_team_cn": m["home_team_cn"],
                "away_team_cn": m["away_team_cn"],
                "kickoff_bjt": m["kickoff_bjt"],
                "kickoff_utc": m["kickoff_utc"],
                "status": m["status"],
                "home_score": m["home_score"],
                "away_score": m["away_score"],
                "venue": m.get("venue") or "",
                "prediction": pred_clean,
                "odds_history": [
                    {
                        "captured_at": o["captured_at"],
                        "source": o["source"],
                        "home_odds": o["home_odds"],
                        "draw_odds": o["draw_odds"],
                        "away_odds": o["away_odds"],
                        "home_implied": o["home_implied"],
                        "draw_implied": o["draw_implied"],
                        "away_implied": o["away_implied"],
                    }
                    for o in trimmed_odds
                ],
            }
        )

    # v2.3 赛前自动锁死今日/明日推荐配串快照（只含硬核3选1单选，一旦锁死绝不事后修改）
    _lock_upcoming_parlays(matches_out)

    # 双线受控 GPT 只读情报风控官（严守 14 天封冻期：只读展示，绝不改任何预测概率与配串！）
    try:
        gpt_cache = refresh_football_gpt_intel(matches_out, max_matches=8)
    except Exception:
        gpt_cache = {}
    for m in matches_out:
        m["gpt_intel"] = gpt_cache.get(m["match_id"])

    reviews = list_reviews(limit=5000)
    for r in reviews:
        r["top3_scores"] = _parse_json_safe(r.get("top3_scores_json"), [])
        r.pop("top3_scores_json", None)
    review_summary = summarize_review_performance(reviews)
    lessons = list_tuning_lessons(limit=40)

    bt = get_latest_backtest()
    if bt:
        bt["details"] = _parse_json_safe(bt.get("details_json"), {})
        bt.pop("details_json", None)

    updated_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M")
    payload = {
        "updated_bjt": updated_bjt,
        "model_version": MODEL_VERSION,
        "audit_window": f"{AUDIT_START_DATE} ~ {AUDIT_END_DATE}",
        "overview": {
            "upcoming_matches": upcoming,
            "locked_predictions": locked,
            "odds_snapshots": snaps,
        },
        "matches": matches_out,
        "reviews": {
            "summary": review_summary,
            "items": reviews,
            "lessons": lessons,
        },
        "backtest": bt,
    }

    (DOCS_DIR / "data.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    (DOCS_DIR / "index.html").write_text(MOBILE_HTML, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    return {"ok": True, "updated_bjt": updated_bjt, "matches_exported": len(matches_out), "reviews_exported": len(reviews)}


MOBILE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>⚽ 足球量化情报官 · 五大联赛与欧冠</title>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111a2e;
      --panel2: #17233d;
      --border: #243454;
      --text: #e6edf7;
      --muted: #8ea1c0;
      --accent: #38bdf8;
      --green: #22c55e;
      --yellow: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5; padding-bottom: 68px;
    }
    header {
      position: sticky; top: 0; z-index: 40;
      background: rgba(11, 17, 32, 0.94); backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border); padding: 10px 18px;
    }
    .head-top { max-width: 1180px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .brand { font-size: 17px; font-weight: 800; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .upd-tag { font-size: 11px; font-weight: 600; color: var(--accent); background: rgba(56,189,248,.12); padding: 2px 9px; border-radius: 999px; border: 1px solid rgba(56,189,248,.28); }
    .upd-btn {
      font-size: 11px; font-weight: 700; color: #fff; background: #1d4ed8;
      border: 1px solid #3b82f6; border-radius: 999px; padding: 3px 10px; cursor: pointer; transition: .15s;
    }
    .upd-btn:hover { background: #2563eb; }
    .upd-btn:disabled { opacity: .6; cursor: wait; }
    .parlay-wrap {
      background: linear-gradient(135deg, rgba(17,26,46,.96), rgba(23,35,61,.92));
      border: 1px solid rgba(56,189,248,.32); border-radius: 12px; padding: 12px 14px; margin-bottom: 12px;
    }
    .parlay-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
    .parlay-grid { display: grid; grid-template-columns: 1fr; gap: 10px; }
    @media (min-width: 760px) { .parlay-grid { grid-template-columns: repeat(2, 1fr); } }
    .parlay-card {
      background: rgba(11,17,32,.78); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    }
    .parlay-title { display: flex; justify-content: space-between; align-items: center; font-size: 13px; font-weight: 800; margin-bottom: 6px; gap: 6px; flex-wrap: wrap; }
    .parlay-leg {
      display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap;
      padding: 5px 7px; border-radius: 7px; background: rgba(23,35,61,.65); margin-bottom: 5px; font-size: 12px; cursor: pointer;
    }
    .parlay-leg:hover { border: 1px solid var(--accent); padding: 4px 6px; }
    .parlay-warn {
      margin-top: 6px; padding: 6px 8px; border-radius: 7px; font-size: 11px; line-height: 1.45;
      background: rgba(245,158,11,.12); border: 1px solid rgba(245,158,11,.35); color: #fbbf24;
    }
    .parlay-ok {
      margin-top: 6px; padding: 5px 8px; border-radius: 7px; font-size: 11px;
      background: rgba(34,197,94,.12); border: 1px solid rgba(34,197,94,.32); color: #4ade80;
    }
    .scope-btn {
      background: var(--panel); color: var(--muted); border: 1px solid var(--border);
      border-radius: 6px; padding: 3px 8px; font-size: 11px; font-weight: 700; cursor: pointer;
    }
    .scope-btn.active { background: #1d4ed8; color: #fff; border-color: #3b82f6; }
    .toast {
      position: fixed; bottom: 72px; right: 16px; z-index: 150; max-width: min(380px, 92vw);
      background: #1e293b; border: 1px solid var(--accent); color: #fff; font-size: 12px;
      padding: 10px 14px; border-radius: 10px; display: none; box-shadow: 0 10px 28px rgba(0,0,0,.5);
    }
    .top-nav { display: none; align-items: center; gap: 6px; flex-wrap: wrap; }
    .top-tab {
      background: transparent; color: var(--muted); border: 1px solid transparent;
      padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 600; transition: .18s;
    }
    .top-tab:hover { color: var(--text); background: var(--panel); }
    .top-tab.active { color: #fff; background: #1d4ed8; border-color: #3b82f6; }
    .container { max-width: 1180px; margin: 0 auto; padding: 14px 14px 28px; }

    /* 底部手机固定导航栏（电脑宽屏自动隐藏，改用右上角导航） */
    .bottom-nav {
      position: fixed; bottom: 0; left: 0; right: 0; z-index: 60;
      background: rgba(15, 23, 42, 0.97); backdrop-filter: blur(10px);
      border-top: 1px solid var(--border); display: grid; grid-template-columns: repeat(4, 1fr);
      padding: 6px 8px calc(6px + env(safe-area-inset-bottom));
    }
    .nav-item {
      background: none; border: none; color: var(--muted); font-size: 11px; font-weight: 700;
      padding: 6px 4px; border-radius: 8px; cursor: pointer; display: flex; flex-direction: column; align-items: center; gap: 2px;
    }
    .nav-item.active { color: var(--accent); background: rgba(56,189,248,.12); }
    @media (min-width: 720px) {
      body { padding-bottom: 24px; }
      .top-nav { display: flex; }
      .bottom-nav { display: none; }
    }

    .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 12px; }
    @media (min-width: 720px) { .kpi-grid { grid-template-columns: repeat(4, 1fr); } }
    .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
    .kpi-l { font-size: 11px; color: var(--muted); }
    .kpi-v { font-size: 20px; font-weight: 800; color: #fff; margin-top: 2px; }
    .kpi-s { font-size: 11px; color: var(--accent); }

    .scroll-row { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 6px; margin-bottom: 8px; scrollbar-width: none; }
    .scroll-row::-webkit-scrollbar { display: none; }
    .chip {
      flex: 0 0 auto; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
      background: var(--panel); border: 1px solid var(--border); color: var(--muted); cursor: pointer;
    }
    .chip.active { background: var(--accent); color: #061325; border-color: var(--accent); }

    .filter-bar { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; align-items: center; justify-content: space-between; }
    .status-seg { display: inline-flex; gap: 6px; flex-wrap: wrap; background: var(--panel); padding: 4px; border-radius: 10px; border: 1px solid var(--border); }
    .st-btn {
      background: transparent; color: var(--muted); border: none; border-radius: 7px;
      padding: 6px 12px; font-size: 12px; font-weight: 700; cursor: pointer; transition: .15s;
    }
    .st-btn:hover { color: var(--text); }
    .st-btn.active { background: #1d4ed8; color: #fff; }
    .pool-bar { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 6px; margin-bottom: 8px; scrollbar-width: none; }
    .pool-bar::-webkit-scrollbar { display: none; }
    .pool-btn {
      flex: 0 0 auto; padding: 5px 11px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer;
      background: var(--panel); border: 1px solid var(--border); color: var(--muted); transition: .15s;
    }
    .pool-btn:hover { color: var(--text); border-color: var(--accent); }
    .pool-btn.active { background: rgba(56,189,248,.18); color: #fff; border-color: var(--accent); }
    .pool-btn.active.val { background: rgba(34,197,94,.20); color: #4ade80; border-color: #22c55e; }
    .pool-btn.active.banker { background: rgba(59,130,246,.22); color: #93c5fd; border-color: #3b82f6; }
    .pool-btn.active.upset { background: rgba(168,85,247,.22); color: #d8b4fe; border-color: #a855f7; }
    .pool-btn.active.risk { background: rgba(239,68,68,.20); color: #f87171; border-color: #ef4444; }
    .tag-val { background: rgba(34,197,94,.18); color: #4ade80; border: 1px solid rgba(34,197,94,.45); padding: 1px 6px; border-radius: 5px; font-size: 11px; font-weight: 700; }
    .tag-banker { background: rgba(59,130,246,.20); color: #93c5fd; border: 1px solid rgba(59,130,246,.45); padding: 1px 6px; border-radius: 5px; font-size: 11px; font-weight: 700; }
    .tag-upset { background: rgba(168,85,247,.22); color: #d8b4fe; border: 1px solid rgba(168,85,247,.48); padding: 1px 6px; border-radius: 5px; font-size: 11px; font-weight: 700; }
    .tag-inj { background: rgba(245,158,11,.18); color: #fbbf24; border: 1px solid rgba(245,158,11,.4); padding: 1px 6px; border-radius: 5px; font-size: 11px; font-weight: 700; }
    .day-group { margin-bottom: 16px; }
    .day-head {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
      background: linear-gradient(90deg, rgba(56,189,248,.14), rgba(17,26,46,.95));
      border: 1px solid rgba(56,189,248,.30); border-radius: 10px; padding: 9px 13px; margin-bottom: 9px;
      font-size: 13px; font-weight: 700;
    }
    select {
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 10px; font-size: 12px; min-width: 150px;
    }

    .match-grid { display: grid; grid-template-columns: 1fr; gap: 10px; }
    @media (min-width: 760px) { .match-grid { grid-template-columns: repeat(2, 1fr); } }

    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 13px;
      cursor: pointer; transition: .15s;
    }
    .card:active { transform: scale(0.99); }
    .rank-bar {
      display: flex; justify-content: space-between; align-items: center;
      padding: 4px 8px; border-radius: 7px; margin-bottom: 8px; font-size: 12px;
      background: rgba(56,189,248,.10); border: 1px solid rgba(56,189,248,.24);
    }
    .mc-meta { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted); margin-bottom: 8px; gap: 6px; flex-wrap: wrap; }
    .lg-tag { background: rgba(56,189,248,.15); color: var(--accent); padding: 2px 8px; border-radius: 6px; font-weight: 800; font-size: 12px; }
    /* v2.4 六大赛事专属耀眼高亮配色徽章 + 卡片左侧色条，一眼分辨什么比赛 */
    .lg-badge {
      display: inline-flex; align-items: center; gap: 3px;
      font-size: 13px; font-weight: 900; padding: 3px 10px; border-radius: 7px;
      letter-spacing: 0.4px; line-height: 1.25; box-shadow: 0 2px 8px rgba(0,0,0,.35);
      vertical-align: middle; white-space: nowrap;
    }
    .lg-badge.sm { font-size: 11px; padding: 2px 7px; border-radius: 5px; box-shadow: none; }
    .lg-UCL { background: linear-gradient(135deg, #3b0764, #6d28d9); color: #fde047; border: 1.5px solid #facc15; text-shadow: 0 1px 3px rgba(0,0,0,.6); }
    .lg-EPL { background: linear-gradient(135deg, #6b21a8, #db2777); color: #ffffff; border: 1.5px solid #f472b6; }
    .lg-LALIGA { background: linear-gradient(135deg, #991b1b, #ea580c); color: #ffffff; border: 1.5px solid #fb923c; }
    .lg-SERIEA { background: linear-gradient(135deg, #1e3a8a, #0284c7); color: #ffffff; border: 1.5px solid #38bdf8; }
    .lg-BUNDESLIGA { background: linear-gradient(135deg, #7f1d1d, #b45309); color: #fef08a; border: 1.5px solid #facc15; }
    .lg-LIGUE1 { background: linear-gradient(135deg, #065f46, #059669); color: #ffffff; border: 1.5px solid #34d399; }
    .card-lg-UCL { border-left: 4px solid #facc15 !important; }
    .card-lg-EPL { border-left: 4px solid #ec4899 !important; }
    .card-lg-LALIGA { border-left: 4px solid #f97316 !important; }
    .card-lg-SERIEA { border-left: 4px solid #38bdf8 !important; }
    .card-lg-BUNDESLIGA { border-left: 4px solid #eab308 !important; }
    .card-lg-LIGUE1 { border-left: 4px solid #10b981 !important; }
    .comp-split-grid { display: grid; grid-template-columns: 1fr; gap: 10px; margin: 10px 0; }
    @media (min-width: 720px) { .comp-split-grid { grid-template-columns: 1fr 1fr; } }
    .comp-card { border-radius: 10px; padding: 11px 13px; background: rgba(11,17,32,.75); }
    .comp-card.ucl { border: 1.5px solid rgba(250,204,21,.55); background: linear-gradient(135deg, rgba(59,7,100,.42), rgba(17,26,46,.92)); }
    .comp-card.top5 { border: 1.5px solid rgba(56,189,248,.48); background: linear-gradient(135deg, rgba(14,116,144,.22), rgba(17,26,46,.92)); }
    .day-head.ucl-head {
      background: linear-gradient(90deg, rgba(109,40,217,.45), rgba(59,7,100,.55), rgba(17,26,46,.95));
      border: 1.5px solid rgba(250,204,21,.62); color: #fde047;
    }
    .rev-scope-bar { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
    .rev-tab {
      padding: 7px 14px; border-radius: 9px; font-size: 13px; font-weight: 800; cursor: pointer;
      background: var(--panel); border: 1px solid var(--border); color: var(--muted); transition: .15s;
    }
    .rev-tab:hover { color: #fff; border-color: var(--accent); }
    .rev-tab.active { background: #1d4ed8; color: #fff; border-color: #3b82f6; }
    .rev-tab.active.ucl-tab { background: linear-gradient(135deg, #4c1d95, #7c3aed); color: #fde047; border-color: #facc15; }
    .rev-tab.active.top5-tab { background: linear-gradient(135deg, #0369a1, #2563eb); color: #fff; border-color: #38bdf8; }
    .teams { display: flex; justify-content: space-between; align-items: center; font-size: 16px; font-weight: 800; gap: 6px; margin-bottom: 8px; }
    .vs-pill { font-size: 14px; padding: 2px 9px; border-radius: 7px; background: #1e293b; font-family: Consolas, monospace; }

    .prob-bar { height: 9px; border-radius: 999px; overflow: hidden; display: flex; background: #1e293b; margin: 6px 0; }
    .pb-h { background: #3b82f6; } .pb-d { background: #94a3b8; } .pb-a { background: #f97316; }
    .prob-txt { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 8px; }

    .pill-row { display: flex; gap: 5px; flex-wrap: wrap; align-items: center; margin-bottom: 6px; }
    .pill { font-size: 11px; padding: 2px 7px; border-radius: 6px; background: var(--panel2); border: 1px solid var(--border); }
    .pill strong { color: var(--accent); }
    .light-GREEN { background: rgba(34,197,94,.16); color: #4ade80; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 700; }
    .light-YELLOW { background: rgba(245,158,11,.16); color: #fbbf24; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 700; }
    .light-RED { background: rgba(239,68,68,.18); color: #f87171; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 700; }

    .section { display: none; }
    .section.active { display: block; }
    .box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 13px; margin-bottom: 12px; }
    .box h4 { margin: 0 0 8px; font-size: 14px; color: var(--accent); }

    /* 手机全屏详情弹窗 */
    .modal {
      position: fixed; inset: 0; background: rgba(2,6,23,.85); z-index: 100;
      display: none; justify-content: center; align-items: flex-end;
    }
    .modal.open { display: flex; }
    .sheet {
      width: min(760px, 100vw); height: 92vh; overflow-y: auto;
      background: #0f172a; border-top: 1px solid var(--border); border-radius: 16px 16px 0 0;
      padding: 16px 14px 40px;
    }
    .sheet-head {
      position: sticky; top: -16px; background: #0f172a; padding: 10px 0 12px; margin-bottom: 10px;
      border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; z-index: 5;
    }
    .btn {
      padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--panel2); color: #fff; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .btn-green { background: #15803d; border-color: #22c55e; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 7px 6px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); }
    textarea { width: 100%; min-height: 180px; background: #0b1326; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px; font-size: 12px; }
    .legend { font-size: 11px; color: var(--muted); background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; margin-bottom: 10px; }
  </style>
</head>
<body>
  <header>
    <div class="head-top">
      <div class="brand">
        <span>⚽ 足球量化情报官 <span class="upd-tag" style="background:rgba(34,197,94,.16);color:#4ade80;border-color:rgba(34,197,94,.4);">v3.1</span></span>
        <a class="upd-btn" style="background:linear-gradient(135deg,#ea580c,#f97316);border-color:#fb923c;text-decoration:none;" href="https://felix82430.github.io/nba-predictor/" title="一键切换到 NBA 篮球量化频道">🏀 切NBA版</a>
        <a class="upd-btn" style="background:linear-gradient(135deg,#991b1b,#dc2626);border-color:#f87171;text-decoration:none;" href="https://felix82430.github.io/cba-predictor/" title="一键切换到 CBA 篮球量化频道">🐉 切CBA版</a>
        <span class="upd-tag" id="updTime">加载中...</span>
        <button class="upd-btn" id="btnManualUpd" onclick="manualUpdateNow(this)" title="点击立即刷新最新数据或唤醒云端重新抓盘">🔄 立即更新</button>
      </div>
      <nav class="top-nav">
        <button class="top-tab active" data-tab="matches" onclick="goTab('matches')">赛程与预测</button>
        <button class="top-tab" data-tab="reviews" onclick="goTab('reviews')">每日赛后复盘</button>
        <button class="top-tab" data-tab="backtest" onclick="goTab('backtest')">历史滚动回测</button>
        <button class="top-tab" data-tab="settings" onclick="goTab('settings')">飞书推送与设置</button>
      </nav>
    </div>
  </header>

  <div class="container">
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-l">近期焦点赛程</div><div class="kpi-v" id="kUp">-</div><div class="kpi-s" id="kSnap">盘口快照 -</div></div>
      <div class="kpi"><div class="kpi-l">实盘赛后命中率</div><div class="kpi-v" id="kRevAcc">-</div><div class="kpi-s" id="kRevSub">待核对</div></div>
      <div class="kpi"><div class="kpi-l">高把握(≥68分)单选猜中</div><div class="kpi-v" id="kHighAcc" style="color:#4ade80;">-</div><div class="kpi-s" id="kClv">均注100元 -</div></div>
      <div class="kpi"><div class="kpi-l">45天历史无作弊验准</div><div class="kpi-v" id="kBt">-</div><div class="kpi-s" id="kBtSub">欧冠+五大联赛真实统计</div></div>
    </div>

    <!-- Tab 1: 赛程预测 -->
    <div id="tab-matches" class="section active">
      <div class="legend">
        <div>🟢绿灯=裸模型与全球赔率同向共识且优势明确(可执行精选) &nbsp;|&nbsp; 🟡黄灯=实力焦灼或轻度分歧(优先看2选1双选/大2.5球或观望) &nbsp;|&nbsp; 🔴红灯=打架/泥潭/逆向砸盘(坚决跳过) · <strong>v3.0 全覆盖市场贝叶斯锚定 + 精选风控，不再强买垃圾局</strong></div>
        <div style="margin-top:4px;color:#94a3b8;">📖 <strong>小白词典：</strong>xG=预计进球数 · 市场锚定=按权重融合全球盘口防跨联赛盲区 · 2选1(1X/X2)=主不败或客不败 · 大2.5精选=总球≥3球黄金池 · Top3=最可能前3比分</div>
      </div>
      <div class="filter-bar">
        <div class="status-seg" id="statusSeg">
          <button class="st-btn active" data-st="SCHEDULED" onclick="setStatus('SCHEDULED', this)">⏳ 未开赛 <span id="cntSched"></span></button>
          <button class="st-btn" data-st="STARTED" onclick="setStatus('STARTED', this)">🏁 已开赛/完场 <span id="cntStart"></span></button>
          <button class="st-btn" data-st="ALL" onclick="setStatus('ALL', this)">📋 全部 <span id="cntAll"></span></button>
        </div>
        <select id="sortSel" onchange="renderMatches()">
          <option value="confidence" selected>🏆 按把握度从高到低</option>
          <option value="time">🕒 按开球时间</option>
        </select>
      </div>
      <div class="pool-bar" id="poolBar">
        <button class="pool-btn active" data-pool="ALL" onclick="setPool('ALL', this)">🔥 全部赛程 <span id="pAll"></span></button>
        <button class="pool-btn val" data-pool="EXEC" onclick="setPool('EXEC', this)">🎯 可执行精选(绿灯≥60·≥1.45) <span id="pExec"></span></button>
        <button class="pool-btn banker" data-pool="BANKER" onclick="setPool('BANKER', this)">🛡️ 真稳胆池(深盘≤1.55) <span id="pBanker"></span></button>
        <button class="pool-btn" data-pool="OU25" onclick="setPool('OU25', this)">⚽ 大2.5球精选(≥58%) <span id="pOu25"></span></button>
        <button class="pool-btn val" data-pool="VALUE" onclick="setPool('VALUE', this)">💎 价值中赔池 <span id="pVal"></span></button>
        <button class="pool-btn upset" data-pool="UPSET" onclick="setPool('UPSET', this)">⚡ 搏冷单挑池(轻注) <span id="pUpset"></span></button>
        <button class="pool-btn" data-pool="BODAN" onclick="setPool('BODAN', this)">🎰 波胆精选 <span id="pBodan"></span></button>
        <button class="pool-btn risk" data-pool="RISK" onclick="setPool('RISK', this)">⚠️ 高危跳过池 <span id="pRisk"></span></button>
      </div>
      <div class="parlay-wrap" id="parlayWrap">
        <div class="parlay-head">
          <div style="font-size:14px;font-weight:800;color:#fff;">🧩 智能配串参考（2串1 · 3串1 · 4串1）& 🎯 比分波胆串 <span style="font-size:11px;font-weight:500;color:var(--muted);">（以下比赛时间均为北京时间 · 把握不足会明说绝不硬凑）</span></div>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <button class="scope-btn active" data-scope="ALL" onclick="setParlayScope('ALL', this)">🗓️ 本轮全部未开赛</button>
            <button class="scope-btn" data-scope="DAY" onclick="setParlayScope('DAY', this)">📅 仅看今明24小时</button>
            <button class="btn" style="padding:3px 9px;font-size:11px;" onclick="toggleParlay(this)">收起</button>
          </div>
        </div>
        <div class="parlay-grid" id="parlayGrid"></div>
      </div>
      <div class="scroll-row" id="lgChips">
        <span class="chip active" onclick="setLg('ALL', this)">🏆 全部</span>
        <span class="chip" onclick="setLg('UCL', this)">⭐ 欧冠</span>
        <span class="chip" onclick="setLg('EPL', this)">🦁 英超</span>
        <span class="chip" onclick="setLg('LALIGA', this)">🔥 西甲</span>
        <span class="chip" onclick="setLg('SERIEA', this)">🛡️ 意甲</span>
        <span class="chip" onclick="setLg('BUNDESLIGA', this)">⚡ 德甲</span>
        <span class="chip" onclick="setLg('LIGUE1', this)">⚜️ 法甲</span>
      </div>
      <div class="match-grid" id="matchGrid"></div>
    </div>

    <!-- Tab 2: 每日复盘 -->
    <div id="tab-reviews" class="section">
      <div class="rev-scope-bar" id="revScopeBar">
        <button class="rev-tab active" data-rscope="ALL" onclick="setRevScope('ALL', this)">🏆 全部赛事复盘 <span id="rcAll"></span></button>
        <button class="rev-tab ucl-tab" data-rscope="UCL" onclick="setRevScope('UCL', this)">⭐ 欧冠专属复盘 <span id="rcUcl"></span></button>
        <button class="rev-tab top5-tab" data-rscope="TOP5" onclick="setRevScope('TOP5', this)">🌍 五大联赛复盘 <span id="rcTop5"></span></button>
        <span style="width:1px;height:18px;background:var(--border);margin:0 2px;"></span>
        <button class="rev-tab" style="padding:5px 10px;font-size:12px;" data-rscope="EPL" onclick="setRevScope('EPL', this)">🦁 英超</button>
        <button class="rev-tab" style="padding:5px 10px;font-size:12px;" data-rscope="LALIGA" onclick="setRevScope('LALIGA', this)">🔥 西甲</button>
        <button class="rev-tab" style="padding:5px 10px;font-size:12px;" data-rscope="SERIEA" onclick="setRevScope('SERIEA', this)">🛡️ 意甲</button>
        <button class="rev-tab" style="padding:5px 10px;font-size:12px;" data-rscope="BUNDESLIGA" onclick="setRevScope('BUNDESLIGA', this)">⚡ 德甲</button>
        <button class="rev-tab" style="padding:5px 10px;font-size:12px;" data-rscope="LIGUE1" onclick="setRevScope('LIGUE1', this)">⚜️ 法甲</button>
      </div>
      <div class="box">
        <h4>📊 实盘战绩总览（⭐ 欧冠与 🌍 五大联赛独立核算）</h4>
        <div id="revSummary" style="font-size:13px;"></div>
      </div>
      <div id="revCards"></div>
    </div>

    <!-- Tab 3: 历史回测 -->
    <div id="tab-backtest" class="section">
      <div id="btWrap"></div>
    </div>

    <!-- Tab 4: 飞书推送与设置 -->
    <div id="tab-settings" class="section">
      <div class="box">
        <h4>📲 云端自动推送计划（电脑关机照常运行 · 0成本免费）</h4>
        <div style="font-size:13px;display:grid;gap:8px;color:var(--text);">
          <div>• <strong>每日 08:17 / 10:17</strong>：双保险核对昨晚完场比分并推送《每日赛后复盘报告》</div>
          <div>• <strong>每日 11:47 / 12:47</strong>：双保险推送《午间焦点赛前初判简报》</div>
          <div>• <strong>每日 19:17 / 20:17 / 21:17</strong>：三重保险推送《晚间盘口更新简报》（休赛日也会推未来48小时预告）</div>
          <div>• <strong>每日 22:17 ~ 次日 03:17（+02:47欧冠加餐）</strong>：v3.0 升级为<strong>赛前 5 小时提前锁单 + 最后 90 分钟强制兜底锁单</strong>，彻底防云端队列断档漏锁盘</div>
        </div>
      </div>
      <div class="box">
        <h4>⚡ 开启顶部「🔄 立即更新」一键唤醒云端实时重算（可选 · 仅存自己浏览器）</h4>
        <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
          默认点顶部「🔄 立即更新」会立刻拉取最新云端数据；若您希望在手机/电脑上<strong>不用等定时、点一下直接唤醒云端服务器现抓最新盘口和首发</strong>，可把您的 GitHub 令牌（仅存在当前浏览器本地，绝不上传）填在下方：
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <input id="ghPatInput" type="password" placeholder="粘贴 ghp_... 令牌（仅存本机浏览器）" style="flex:1;min-width:210px;background:#0b1326;color:#fff;border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12px;" />
          <button class="btn btn-green" onclick="saveGhPat()">💾 保存到本机浏览器</button>
          <button class="btn" onclick="clearGhPat()">🗑️ 清除</button>
        </div>
        <div id="ghPatStatus" style="font-size:11px;color:var(--accent);margin-top:6px;"></div>
      </div>
      <div class="box">
        <h4>⚙️ 密钥安全与本机完整控制台说明</h4>
        <div style="font-size:13px;color:var(--muted);display:grid;gap:8px;">
          <div>• 为防止飞书机器人 Webhook 密钥泄露，本云端展示页仅做安全只读展示，不存放任何服务端密钥。</div>
          <div>• 如需修改飞书 Webhook、手动实时抓拍盘口或运行本地批量分析，请在本机双击 <strong style="color:#fff;">启动足球预测软件.bat</strong> 访问 <strong style="color:var(--accent);">http://127.0.0.1:8765</strong>。</div>
          <div style="margin-top:4px;">
            <a href="https://github.com/Felix82430/football-predictor/actions" target="_blank" rel="noopener" class="btn btn-green" style="text-decoration:none;display:inline-block;">🚀 打开云端推送后台（也可手动点 Run workflow）</a>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- 底部手机导航（手机小屏自动显示） -->
  <div class="bottom-nav">
    <button class="nav-item active" data-tab="matches" onclick="goTab('matches')"><span>⚽</span><span>赛程预测</span></button>
    <button class="nav-item" data-tab="reviews" onclick="goTab('reviews')"><span>📋</span><span>赛后复盘</span></button>
    <button class="nav-item" data-tab="backtest" onclick="goTab('backtest')"><span>📊</span><span>历史回测</span></button>
    <button class="nav-item" data-tab="settings" onclick="goTab('settings')"><span>📲</span><span>飞书设置</span></button>
  </div>

  <!-- 单场详情抽屉 -->
  <div class="modal" id="modal" onclick="if(event.target===this) closeSheet()">
    <div class="sheet" id="sheet"></div>
  </div>
  <div class="toast" id="toast"></div>

  <script>
    let DATA = null;
    let curLg = 'ALL';
    let curStatus = 'SCHEDULED';
    let curPool = 'ALL';
    let curParlayScope = 'ALL';
    let curRevScope = 'ALL';
    const OUT_ZH = { H: '主胜', D: '平局', A: '客胜' };
    const LIGHT_ZH = { GREEN: '🟢 稳健一致', YELLOW: '🟡 留意分歧', RED: '🔴 高危红灯' };
    const LG_META = {
      UCL: { icon: '⭐', name: '欧冠' },
      EPL: { icon: '🦁', name: '英超' },
      LALIGA: { icon: '🔥', name: '西甲' },
      SERIEA: { icon: '🛡️', name: '意甲' },
      BUNDESLIGA: { icon: '⚡', name: '德甲' },
      LIGUE1: { icon: '⚜️', name: '法甲' },
    };
    const LG_NAME_TO_CODE = { '欧冠': 'UCL', '英超': 'EPL', '西甲': 'LALIGA', '意甲': 'SERIEA', '德甲': 'BUNDESLIGA', '法甲': 'LIGUE1' };

    function renderLgBadge(code, name, sm = false) {
      const c = code || LG_NAME_TO_CODE[name] || '';
      const meta = LG_META[c];
      const label = meta ? `${meta.icon} ${meta.name}` : (name || c || '赛事');
      const cls = meta ? `lg-badge lg-${c}${sm ? ' sm' : ''}` : `lg-tag`;
      return `<span class="${cls}">${label}</span>`;
    }

    function setRevScope(sc, btn) {
      curRevScope = sc;
      document.querySelectorAll('#revScopeBar .rev-tab').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      renderReviews();
    }

    function setParlayScope(sc, btn) {
      curParlayScope = sc;
      document.querySelectorAll('.scope-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      renderParlays();
    }

    function getMatchOddsForRec(m) {
      const p = m.prediction;
      if (!p || !m.odds_history || !m.odds_history.length) return null;
      const last = m.odds_history[m.odds_history.length - 1];
      if (p.recommended_outcome === 'H') return last.home_odds || null;
      if (p.recommended_outcome === 'D') return last.draw_odds || null;
      if (p.recommended_outcome === 'A') return last.away_odds || null;
      return null;
    }

    function getMatchPoolFlags(m) {
      const p = m.prediction;
      if (!p || !p.confidence) return { isExec: false, isOu25: false, isValue: false, isBanker: false, isUpset: false, isBodan: false, isRisk: false, isMidHomeTrap: false, recOdds: null, top3Sum: 0 };
      const sc = p.confidence.score || 0;
      const recOdds = getMatchOddsForRec(m);
      const hasEv = !!(p.value_ev && p.value_ev.best_value);
      const top3Sum = (p.top3_scores || []).reduce((s, x) => s + (x.prob || 0), 0);
      const totXg = (p.final_home_xg || 0) + (p.final_away_xg || 0);
      const tNote = p.traffic_note || '';
      const isReverseCrash = tNote.includes('逆向砸盘');
      const isConflict = tNote.includes('打架');
      const isLowOddsMeat = !!(recOdds && recOdds < 1.45);
      const isExecRaw = (p.confidence.is_executable !== undefined)
        ? !!p.confidence.is_executable
        : (p.traffic_light === 'GREEN' && sc >= 60 && !isReverseCrash);
      // v3.1 可执行精选剔除 <1.45 低赔蚊子肉（107场实盘: <1.45 亏-343元 vs 1.45~2.20 赚+1038元 / ROI+23.6%）
      const isExec = isExecRaw && !isLowOddsMeat;
      const isOu25 = (p.confidence.is_ou25_featured !== undefined)
        ? !!p.confidence.is_ou25_featured
        : ((p.over_25_prob || 0) >= 0.58 && !isReverseCrash);
      const isBanker = isExec && sc >= 72 && (!recOdds || recOdds <= 1.65);
      const isValue = isExec && ((recOdds && recOdds >= 1.65) || hasEv);
      const isUpset = !isReverseCrash && (!!p.confidence.is_upset_value || (recOdds && recOdds >= 2.20 && hasEv));
      const isBodan = totXg > 0 && totXg <= 3.05 && top3Sum >= 0.28 && p.traffic_light !== 'RED';
      const isRisk = isReverseCrash || p.traffic_light === 'RED' || (p.odds_trend_note || '').includes('异常变盘');
      const isMidHomeTrap = !!p.confidence.is_mid_home_trap;
      return { isExec, isLowOddsMeat, isOu25, isValue, isBanker, isUpset, isBodan, isRisk, isMidHomeTrap, recOdds, top3Sum };
    }

    function showToast(msg, ms = 4200) {
      const el = document.getElementById('toast');
      if (!el) return;
      el.innerHTML = msg;
      el.style.display = 'block';
      clearTimeout(window._tt);
      window._tt = setTimeout(() => { el.style.display = 'none'; }, ms);
    }

    function toggleParlay(btn) {
      const g = document.getElementById('parlayGrid');
      const hidden = g.style.display === 'none';
      g.style.display = hidden ? 'grid' : 'none';
      btn.textContent = hidden ? '收起' : '展开';
    }

    function refreshGhPatStatus() {
      const el = document.getElementById('ghPatStatus');
      if (!el) return;
      const saved = localStorage.getItem('fp_gh_pat');
      el.textContent = saved
        ? '✅ 已在本机浏览器绑定一键云端触发钥匙：点击顶部「🔄 立即更新」会自动唤醒云端服务器现抓最新盘口！'
        : 'ℹ️ 当前未绑定令牌：点击顶部「🔄 立即更新」将秒速拉取最新已生成数据；绑定后可一键触发云端服务器重新抓盘重算。';
    }

    function saveGhPat() {
      const v = (document.getElementById('ghPatInput').value || '').trim();
      if (!v) return showToast('请先粘贴令牌再保存');
      localStorage.setItem('fp_gh_pat', v);
      document.getElementById('ghPatInput').value = '';
      refreshGhPatStatus();
      showToast('✅ 已保存到当前浏览器！现在点顶部「🔄 立即更新」可直接唤醒云端实时抓盘重算！');
    }

    function clearGhPat() {
      localStorage.removeItem('fp_gh_pat');
      refreshGhPatStatus();
      showToast('已清除本机浏览器保存的令牌');
    }

    async function manualUpdateNow(btn) {
      if (btn) { btn.disabled = true; btn.textContent = '⏳ 更新中...'; }
      const prevUpd = DATA ? DATA.updated_bjt : '';
      try {
        const res = await fetch('./data.json?t=' + Date.now(), { cache: 'no-store' });
        const fresh = await res.json();
        const changed = fresh.updated_bjt !== prevUpd;
        DATA = fresh;
        applyDataToPage();

        const pat = localStorage.getItem('fp_gh_pat');
        if (pat) {
          showToast('⚡ 已刷新本地缓存，正在唤醒云端服务器现抓最新盘口与赛果（约需 45~70 秒）...', 8000);
          const trig = await fetch('https://api.github.com/repos/Felix82430/football-predictor/actions/workflows/football_auto_push.yml/dispatches', {
            method: 'POST',
            headers: {
              'Accept': 'application/vnd.github+json',
              'Authorization': 'Bearer ' + pat,
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({ ref: 'main', inputs: { task: 'auto', force: false } }),
          });
          if (trig.status === 204) {
            if (btn) btn.textContent = '⚡ 云端抓取中...';
            let tries = 0;
            const poll = setInterval(async () => {
              tries++;
              try {
                const r2 = await fetch('./data.json?t=' + Date.now(), { cache: 'no-store' });
                const d2 = await r2.json();
                if (d2.updated_bjt !== fresh.updated_bjt) {
                  clearInterval(poll);
                  DATA = d2;
                  applyDataToPage();
                  if (btn) { btn.disabled = false; btn.textContent = '🔄 立即更新'; }
                  showToast('✅ 云端现抓完成！已自动刷新至最新时间：' + d2.updated_bjt, 6000);
                  return;
                }
              } catch (e) {}
              if (tries >= 12) {
                clearInterval(poll);
                if (btn) { btn.disabled = false; btn.textContent = '🔄 立即更新'; }
                showToast('ℹ️ 云端任务仍在排队发布，稍等片刻再点一下「🔄 立即更新」即可看到最新盘口。', 5000);
              }
            }, 10000);
            return;
          } else {
            showToast('⚠️ 云端触发失败(HTTP ' + trig.status + ')，请检查「飞书推送与设置」里的令牌是否有效。', 6000);
          }
        } else {
          showToast(
            changed
              ? '✅ 已拉取最新数据（更新时间：' + fresh.updated_bjt + '）！'
              : '✅ 已重新拉取最新文件（当前版本：' + fresh.updated_bjt + '）。如需现抓最新盘口，可点「飞书推送与设置」绑定一次令牌或一键跳转云端后台触发。',
            6000
          );
        }
      } catch (e) {
        showToast('刷新失败：' + e.message);
      } finally {
        if (btn && btn.textContent !== '⚡ 云端抓取中...') {
          btn.disabled = false;
          btn.textContent = '🔄 立即更新';
        }
      }
    }

    function renderParlays() {
      const wrap = document.getElementById('parlayWrap');
      const grid = document.getElementById('parlayGrid');
      if (!DATA || !wrap || !grid) return;

      const nowMs = Date.now();
      const scopeLabel = curParlayScope === 'DAY' ? '今明24小时内' : '本轮';

      // 仅针对未开赛且已出预测的比赛生成配串与比分波胆串
      const cands = DATA.matches
        .filter(m => {
          if (m.status !== 'SCHEDULED' || !m.prediction || !m.prediction.confidence) return false;
          if (curLg !== 'ALL' && m.league_code !== curLg) return false;
          if (curParlayScope === 'DAY' && m.kickoff_utc) {
            const diffH = (Date.parse(m.kickoff_utc) - nowMs) / 3600000;
            if (isNaN(diffH) || diffH < -0.5 || diffH > 28) return false;
          }
          return true;
        })
        .map(m => {
          const p = m.prediction;
          const f = getMatchPoolFlags(m);
          const sc = p.confidence.score || 0;
          const rec = p.recommended_outcome;
          const recProb = rec === 'H' ? p.final_prob_home : (rec === 'D' ? p.final_prob_draw : p.final_prob_away);
          const dc = (p.lottery && p.lottery.double_chance) || {};
          const dcSide = p.final_prob_home >= p.final_prob_away ? `${m.home_team_cn}不输(胜/平)` : `${m.away_team_cn}不输(平/负)`;
          const dcProb = p.final_prob_home >= p.final_prob_away ? (dc['1X'] || 0) : (dc['X2'] || 0);
          const tNote = p.traffic_note || '';
          const isConflict = tNote.includes('看法') && tNote.includes('打架');
          const totXg = (p.final_home_xg || 0) + (p.final_away_xg || 0);
          const top3 = p.top3_scores || [];
          const top1Prob = top3[0] ? (top3[0].prob || 0) : 0;
          const top2Sum = top3.slice(0, 2).reduce((s, x) => s + (x.prob || 0), 0);
          const top3Sum = top3.reduce((s, x) => s + (x.prob || 0), 0);
          return { m, p, f, sc, rec, recProb, dcSide, dcProb, isConflict, totXg, top3, top1Prob, top2Sum, top3Sum };
        })
        .filter(x => x.p.traffic_light !== 'RED' && !x.isConflict);

      // v2.2 合法直串候选：赔率 >= 1.18（保留1.20~1.24真深盘强队），真稳胆优先、避开中低赔主胜陷阱
      const cleanStraight = cands
        .filter(x => x.f.recOdds && x.f.recOdds >= 1.18)
        .sort((a, b) =>
          (b.f.isBanker ? 1 : 0) - (a.f.isBanker ? 1 : 0) ||
          ((b.p.traffic_light === 'GREEN' && !b.f.isMidHomeTrap) ? 1 : 0) - ((a.p.traffic_light === 'GREEN' && !a.f.isMidHomeTrap) ? 1 : 0) ||
          (b.p.traffic_light === 'GREEN' ? 1 : 0) - (a.p.traffic_light === 'GREEN' ? 1 : 0) ||
          b.sc - a.sc
        );

      const greenOnly = cleanStraight.filter(x => x.p.traffic_light === 'GREEN');
      const cards = [];

      const fmtLeg = (x, useDc = false) => `
        <div class="parlay-leg" onclick="openSheet('${x.m.match_id}')">
          <div>${renderLgBadge(x.m.league_code, x.m.league_name, true)} <strong>${x.m.home_team_cn} vs ${x.m.away_team_cn}</strong> <span style="color:var(--muted);font-size:11px;">北京时间 ${(x.m.kickoff_bjt||'').slice(5)} · ${x.p.traffic_light==='GREEN'?'🟢':'🟡'}${x.sc.toFixed(0)}分${x.f.isMidHomeTrap?' ⚠️防平':''}</span></div>
          <div style="text-align:right;white-space:nowrap;">
            <strong style="color:${useDc ? '#38bdf8' : '#4ade80'};">${useDc ? x.dcSide : OUT_ZH[x.rec] + (x.f.recOdds ? ' @' + Number(x.f.recOdds).toFixed(2) : '')}</strong>
            <span style="color:var(--muted);font-size:11px;"> (${((useDc ? x.dcProb : x.recProb)*100).toFixed(0)}%)</span>
          </div>
        </div>`;

      const evalStraightNote = (legs, nName, minGoodScore = 70) => {
        const allGreen = legs.every(x => x.p.traffic_light === 'GREEN');
        const hasMidTrap = legs.some(x => x.f.isMidHomeTrap);
        const minSc = Math.min(...legs.map(x => x.sc));
        if (allGreen && !hasMidTrap && minSc >= minGoodScore) {
          return `<div class="parlay-ok">✅ 质量达标：全部为🟢绿灯高把握场次（最低 ${minSc.toFixed(0)} 分，无中低赔主胜陷阱），可重点参考${nName==='4串1' ? '（4串1容错率低，仍建议轻仓娱乐）' : ''}。</div>`;
        }
        const reasons = [];
        if (!allGreen) reasons.push('包含🟡黄灯分歧场');
        if (hasMidTrap) reasons.push('含1.50~1.80中低赔主胜易平陷阱');
        if (minSc < minGoodScore) reasons.push(`最低场把握仅 ${minSc.toFixed(0)} 分`);
        return `<div class="parlay-warn">⚠️ 实话提醒：${scopeLabel}没有特别有把握的 ${nName}（${reasons.join('、')}），以上为次优备选，不建议重注，优先缩成 2串1 或直接观望跳过！</div>`;
      };

      // v2.5 宁缺毋滥真稳胆池：仅绿灯 + ≥70分 + 赔率1.18~1.65 + 非中低赔主胜陷阱（不够场次绝不硬凑！）
      const strictBankers = greenOnly.filter(x => x.sc >= 70 && x.f.recOdds >= 1.18 && x.f.recOdds <= 1.65 && !x.f.isMidHomeTrap);
      const funCards = [];

      // 1. 稳健 2串1（宁缺毋滥）
      if (strictBankers.length >= 2) {
        const legs = strictBankers.slice(0, 2);
        const odd = legs.reduce((a, x) => a * Number(x.f.recOdds), 1);
        const prob = legs.reduce((a, x) => a * x.recProb, 1);
        cards.push(`
          <div class="parlay-card">
            <div class="parlay-title">
              <span style="color:#93c5fd;">🛡️ 稳健 2 串 1（单选3选1·全中才算红）</span>
              <span class="pill">约 <strong>${odd.toFixed(2)}倍</strong> · 联合胜率 ${(prob*100).toFixed(0)}%</span>
            </div>
            ${legs.map(x => fmtLeg(x, false)).join('')}
            ${evalStraightNote(legs, '2串1', 70)}
          </div>`);
      } else {
        cards.push(`<div class="parlay-card"><div class="parlay-title"><span style="color:#93c5fd;">🛡️ 稳健 2 串 1（宁缺毋滥）</span></div><div class="parlay-warn">🛑 ${scopeLabel}真稳胆仅 ${strictBankers.length} 场（不足 2 场）：<strong>今日不出稳健 2 串 1，绝不拿焦灼球硬凑！</strong>建议只看单场或休息观望。</div></div>`);
      }

      // 2. 稳带搏 2串1（1真稳胆 + 1绿灯高赔>=1.75）
      const banker1 = strictBankers[0];
      const value1 = greenOnly.find(x => banker1 && x.m.match_id !== banker1.m.match_id && x.f.recOdds >= 1.75 && x.sc >= 58 && !x.f.isMidHomeTrap);
      if (banker1 && value1) {
        const legs = [banker1, value1];
        const odd = legs.reduce((a, x) => a * Number(x.f.recOdds), 1);
        const prob = legs.reduce((a, x) => a * x.recProb, 1);
        cards.push(`
          <div class="parlay-card">
            <div class="parlay-title">
              <span style="color:#4ade80;">💎 稳带搏 2 串 1（1真稳胆 + 1绿灯高赔）</span>
              <span class="pill">约 <strong>${odd.toFixed(2)}倍</strong> · 联合胜率 ${(prob*100).toFixed(0)}%</span>
            </div>
            ${legs.map(x => fmtLeg(x, false)).join('')}
            <div class="parlay-ok">✅ 1场真稳胆打底 + 1场绿灯高赔拉倍率，理性轻仓博高回报。</div>
          </div>`);
      } else {
        cards.push(`<div class="parlay-card"><div class="parlay-title"><span style="color:#4ade80;">💎 稳带搏 2 串 1</span></div><div class="parlay-warn">🛑 ${scopeLabel}缺少合格「真稳胆 + 绿灯高赔」搭档，宁缺毋滥暂不强推。</div></div>`);
      }

      // 3. 稳健 3串1（宁缺毋滥：至少3场真稳胆才出）
      if (strictBankers.length >= 3) {
        const legs = strictBankers.slice(0, 3);
        const odd = legs.reduce((a, x) => a * Number(x.f.recOdds), 1);
        const prob = legs.reduce((a, x) => a * x.recProb, 1);
        cards.push(`
          <div class="parlay-card" style="grid-column:1/-1;">
            <div class="parlay-title">
              <span style="color:#38bdf8;">🔥 稳健 3 串 1（3场真稳胆直串）</span>
              <span class="pill">约 <strong>${odd.toFixed(2)}倍</strong> · 联合胜率 ${(prob*100).toFixed(0)}%</span>
            </div>
            ${legs.map(x => fmtLeg(x, false)).join('')}
            ${evalStraightNote(legs, '3串1', 70)}
          </div>`);
      }

      // 4. 高倍 4串1（降格为折叠娱乐彩蛋，不再挂“稳健”误导人）
      if (cleanStraight.length >= 4) {
        const legs = (greenOnly.length >= 4 ? greenOnly : cleanStraight).slice(0, 4);
        const odd = legs.reduce((a, x) => a * Number(x.f.recOdds), 1);
        const prob = legs.reduce((a, x) => a * x.recProb, 1);
        funCards.push(`
          <div class="parlay-card">
            <div class="parlay-title">
              <span style="color:#f59e0b;">🎰 高倍 4 串 1（娱乐彩蛋 · 连黑属常态）</span>
              <span class="pill">约 <strong>${odd.toFixed(2)}倍</strong> · 联合胜率 ${(prob*100).toFixed(0)}%</span>
            </div>
            ${legs.map(x => fmtLeg(x, false)).join('')}
            <div class="parlay-warn">⚠️ 数学真相：4串1 必须 4 场全中（哪怕单场65%胜率，4场全中也仅17.8%），仅限极小额娱乐，严禁重注！</div>
          </div>`);
      }

      // 5. 🎯 比分波胆 2串1 & 3串1（同样收入高倍娱乐彩蛋折叠区）
      const scoreSorted = cands
        .filter(x => x.top3.length >= 3 && x.totXg > 0)
        .sort((a, b) => {
          const aGood = (a.totXg <= 3.05 && a.top3Sum >= 0.28) ? 1 : 0;
          const bGood = (b.totXg <= 3.05 && b.top3Sum >= 0.28) ? 1 : 0;
          return bGood - aGood || b.top3Sum - a.top3Sum;
        });

      const fmtScoreLeg = (x) => `
        <div class="parlay-leg" onclick="openSheet('${x.m.match_id}')">
          <div>
            ${renderLgBadge(x.m.league_code, x.m.league_name, true)} <strong>${x.m.home_team_cn} vs ${x.m.away_team_cn}</strong>
            <span style="color:var(--muted);font-size:11px;">北京时间 ${(x.m.kickoff_bjt||'').slice(5)} · 预计总球(xG) ${x.totXg.toFixed(2)}</span>
          </div>
          <div style="display:flex;gap:4px;flex-wrap:wrap;align-items:center;">
            ${x.top3.map((t, i) => `<span class="pill" style="${i===0?'border-color:#c084fc;':''}"><strong>${t.score}</strong> ${(t.prob*100).toFixed(0)}%</span>`).join('')}
            <span style="color:#c084fc;font-size:11px;font-weight:700;">合${(x.top3Sum*100).toFixed(0)}%</span>
          </div>
        </div>`;

      if (scoreSorted.length >= 2) {
        const legs = scoreSorted.slice(0, 2);
        const p1 = legs.reduce((a, x) => a * x.top1Prob, 1);
        const p3 = legs.reduce((a, x) => a * x.top3Sum, 1);
        funCards.push(`
          <div class="parlay-card">
            <div class="parlay-title">
              <span style="color:#c084fc;">🎯 比分波胆 2 串 1（3×3小包围彩蛋）</span>
              <span class="pill">9注包围 <strong>${(p3*100).toFixed(1)}%</strong> · 首选直串 ${(p1*100).toFixed(1)}%</span>
            </div>
            ${legs.map(fmtScoreLeg).join('')}
            <div class="parlay-warn">⚠️ 波胆串属高倍以小博大彩蛋，仅建议极小额娱乐。</div>
          </div>`);
      }

      if (scoreSorted.length >= 3) {
        const legs = scoreSorted.slice(0, 3);
        const p1 = legs.reduce((a, x) => a * x.top1Prob, 1);
        const p2 = legs.reduce((a, x) => a * x.top2Sum, 1);
        funCards.push(`
          <div class="parlay-card" style="grid-column:1/-1;">
            <div class="parlay-title">
              <span style="color:#e879f9;">🎰 比分波胆 3 串 1（百里挑一高倍彩蛋 · 2×2×2=8注）</span>
              <span class="pill">8注包围 <strong>${(p2*100).toFixed(1)}%</strong> · 首选直串 ${(p1*100).toFixed(2)}%</span>
            </div>
            ${legs.map(fmtScoreLeg).join('')}
            <div class="parlay-warn">⚠️ 理性提醒：波胆 3 串 1 命中极低，仅限极小额彩票娱乐，切忌重注！</div>
          </div>`);
      }

      if (funCards.length) {
        cards.push(`
          <details style="grid-column:1/-1;background:rgba(15,23,42,.65);border:1px dashed rgba(245,158,11,.42);border-radius:10px;padding:8px 11px;">
            <summary style="cursor:pointer;font-size:12px;font-weight:800;color:#fbbf24;">🎰 点击展开高倍娱乐彩蛋区（4串1 / 波胆2串1 / 波胆3串1 · 连黑属常态，绝非稳胆）</summary>
            <div class="parlay-grid" style="margin-top:9px;">${funCards.join('')}</div>
          </details>`);
      }

      if (!cards.length) {
        grid.innerHTML = `<div style="font-size:12px;color:var(--muted);">当前筛选下暂无未开赛预测场次，请切换「本轮全部未开赛」或“全部”联赛查看。</div>`;
      } else {
        grid.innerHTML = cards.join('');
      }
    }

    function setPool(pool, btn) {
      curPool = pool;
      document.querySelectorAll('#poolBar .pool-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      renderMatches();
    }

    function goTab(name) {
      document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
      document.querySelectorAll('.nav-item, .top-tab').forEach(b => {
        b.classList.toggle('active', b.getAttribute('data-tab') === name);
      });
      const el = document.getElementById('tab-' + name);
      if (el) el.classList.add('active');
      window.scrollTo(0, 0);
    }

    function setStatus(st, btn) {
      curStatus = st;
      document.querySelectorAll('#statusSeg .st-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      renderMatches();
    }

    function setLg(lg, el) {
      curLg = lg;
      document.querySelectorAll('#lgChips .chip').forEach(c => c.classList.remove('active'));
      el.classList.add('active');
      renderMatches();
    }

    function refreshStatusCounts() {
      if (!DATA) return;
      const scoped = DATA.matches.filter(m => curLg === 'ALL' || m.league_code === curLg);
      const nSched = scoped.filter(m => m.status === 'SCHEDULED').length;
      const nStart = scoped.filter(m => m.status !== 'SCHEDULED').length;
      document.getElementById('cntSched').textContent = `(${nSched})`;
      document.getElementById('cntStart').textContent = `(${nStart})`;
      document.getElementById('cntAll').textContent = `(${scoped.length})`;
    }

    function applyDataToPage() {
      if (!DATA) return;
      document.getElementById('updTime').textContent = '更新：' + DATA.updated_bjt;
      document.getElementById('kUp').textContent = DATA.overview.upcoming_matches + ' 场';
      document.getElementById('kSnap').textContent = '盘口快照 ' + DATA.overview.odds_snapshots + ' 条';

      const rs = DATA.reviews.summary;
      if (rs && rs.total > 0) {
        document.getElementById('kRevAcc').textContent = (rs.outcome_acc * 100).toFixed(1) + '%';
        const roiTxt = rs.flat_roi != null ? ` · 回报率(ROI) ${rs.flat_roi>=0?'+':''}${rs.flat_roi}%` : '';
        document.getElementById('kRevSub').textContent = `${rs.outcome_hits}/${rs.total}场${roiTxt}`;
        const hi = (rs.tier_stats || {})['高把握(≥68分)'];
        document.getElementById('kHighAcc').textContent = hi ? `${(hi.acc*100).toFixed(0)}% (${hi.hits}/${hi.total})` : '-';
        document.getElementById('kClv').textContent = rs.flat_profit != null ? `单场均注100元 ${rs.flat_profit>=0?'+':''}${rs.flat_profit}元` : '硬核3选1统计';
      }
      if (DATA.backtest) {
        document.getElementById('kBt').textContent = (DATA.backtest.outcome_accuracy * 100).toFixed(1) + '%';
        document.getElementById('kBtSub').textContent = `${DATA.backtest.total_matches}场 · 前3比分(Top3) ${(DATA.backtest.top3_score_accuracy*100).toFixed(1)}%`;
      }

      renderMatches();
      renderReviews();
      renderBacktest();
      refreshGhPatStatus();
    }

    async function boot() {
      const res = await fetch('./data.json?t=' + Date.now(), { cache: 'no-store' });
      DATA = await res.json();
      applyDataToPage();
    }

    function renderMatches() {
      if (!DATA) return;
      refreshStatusCounts();
      renderParlays();
      const sort = document.getElementById('sortSel').value;
      const baseList = DATA.matches.filter(m =>
        (curLg === 'ALL' || m.league_code === curLg) &&
        (curStatus === 'ALL' || (curStatus === 'STARTED' ? m.status !== 'SCHEDULED' : m.status === curStatus))
      );

      // 实时刷新策略池计数（v3.0 新增可执行精选池 + 大2.5球精选池）
      let nExec = 0, nOu25 = 0, nVal = 0, nBanker = 0, nUpset = 0, nBodan = 0, nRisk = 0;
      baseList.forEach(m => {
        const f = getMatchPoolFlags(m);
        if (f.isExec) nExec++;
        if (f.isOu25) nOu25++;
        if (f.isValue) nVal++;
        if (f.isBanker) nBanker++;
        if (f.isUpset) nUpset++;
        if (f.isBodan) nBodan++;
        if (f.isRisk) nRisk++;
      });
      document.getElementById('pAll').textContent = `(${baseList.length})`;
      if (document.getElementById('pExec')) document.getElementById('pExec').textContent = `(${nExec})`;
      if (document.getElementById('pOu25')) document.getElementById('pOu25').textContent = `(${nOu25})`;
      document.getElementById('pVal').textContent = `(${nVal})`;
      document.getElementById('pBanker').textContent = `(${nBanker})`;
      if (document.getElementById('pUpset')) document.getElementById('pUpset').textContent = `(${nUpset})`;
      if (document.getElementById('pBodan')) document.getElementById('pBodan').textContent = `(${nBodan})`;
      document.getElementById('pRisk').textContent = `(${nRisk})`;

      let list = baseList.filter(m => {
        if (curPool === 'ALL') return true;
        const f = getMatchPoolFlags(m);
        if (curPool === 'EXEC') return f.isExec;
        if (curPool === 'OU25') return f.isOu25;
        if (curPool === 'VALUE') return f.isValue;
        if (curPool === 'BANKER') return f.isBanker;
        if (curPool === 'UPSET') return f.isUpset;
        if (curPool === 'BODAN') return f.isBodan;
        if (curPool === 'RISK') return f.isRisk;
        return true;
      });

      if (sort === 'confidence') {
        list.sort((a, b) => {
          const sa = a.prediction && a.prediction.confidence ? a.prediction.confidence.score : -1;
          const sb = b.prediction && b.prediction.confidence ? b.prediction.confidence.score : -1;
          return sb - sa;
        });
      } else {
        list.sort((a, b) => curStatus === 'STARTED' ? b.kickoff_utc.localeCompare(a.kickoff_utc) : a.kickoff_utc.localeCompare(b.kickoff_utc));
      }

      const grid = document.getElementById('matchGrid');
      if (!list.length) {
        grid.innerHTML = `<div class="box" style="text-align:center;color:var(--muted);">当前筛选下暂无比赛</div>`;
        return;
      }

      grid.innerHTML = list.map((m, idx) => {
        const p = m.prediction;
        const c = p && p.confidence;
        const flags = getMatchPoolFlags(m);
        const injCnt = (p && p.news_injuries && p.news_injuries.injuries) ? p.news_injuries.injuries.length : 0;
        const score = m.status === 'SCHEDULED' ? 'VS' : `${m.home_score ?? '-'}:${m.away_score ?? '-'}`;
        const lot = p && p.lottery ? p.lottery : {};
        const dc = lot.double_chance || {};
        const bestTg = lot.best_total_goals_range || {};
        const ev = p && p.value_ev && p.value_ev.best_value;

        return `
          <div class="card card-lg-${m.league_code}" onclick="openSheet('${m.match_id}')">
            ${c ? `
              <div class="rank-bar">
                <span><strong style="color:#38bdf8;">${sort==='confidence'?'No.'+(idx+1)+' ':''}${c.stars}</strong> 把握度 <strong>${c.score.toFixed(0)}分</strong> ${flags.isBanker ? '<span class="tag-banker">🛡️真稳胆</span>' : (flags.isExec ? '<span class="tag-val">🎯可执行精选</span>' : (flags.isLowOddsMeat ? '<span class="tag-inj">⚠️低赔勿单买</span>' : '<span class="pill" style="color:#94a3b8;">👀观望/2选1</span>'))} ${flags.isOu25 ? '<span class="tag-val" style="border-color:#f59e0b;color:#fde047;">🔥大2.5精选</span>' : ''} ${flags.isMidHomeTrap ? '<span class="tag-inj">⚠️主胜防平</span>' : ''}</span>
                <span style="color:var(--muted);font-size:11px;">${c.tier}</span>
              </div>` : ''}
            <div class="mc-meta">
              <div>${renderLgBadge(m.league_code, m.league_name)} &nbsp;北京时间 ${m.kickoff_bjt} ${p && p.is_locked ? '<span style="color:#38bdf8;font-weight:700;">🔒锁盘</span>' : ''}</div>
              <div>${p ? `<span class="light-${p.traffic_light}">${LIGHT_ZH[p.traffic_light] || ''}</span>` : '<span style="color:var(--muted);">待云端更新</span>'}</div>
            </div>
            <div class="teams">
              <span>${m.home_team_cn}</span>
              <span class="vs-pill">${score}</span>
              <span>${m.away_team_cn}</span>
            </div>
            ${p ? `
              <div class="prob-bar">
                <div class="pb-h" style="width:${(p.final_prob_home*100).toFixed(1)}%"></div>
                <div class="pb-d" style="width:${(p.final_prob_draw*100).toFixed(1)}%"></div>
                <div class="pb-a" style="width:${(p.final_prob_away*100).toFixed(1)}%"></div>
              </div>
              <div class="prob-txt">
                <span>主 ${(p.final_prob_home*100).toFixed(1)}%</span>
                <span>平 ${(p.final_prob_draw*100).toFixed(1)}% · 主推 <strong style="color:#fff;">${OUT_ZH[p.recommended_outcome]}${flags.recOdds ? ` @${Number(flags.recOdds).toFixed(2)}` : ''}</strong></span>
                <span>客 ${(p.final_prob_away*100).toFixed(1)}%</span>
              </div>
              <div class="pill-row">
                <span style="font-size:11px;color:var(--muted);">最可能比分:</span>
                ${(p.top3_scores||[]).map(x=>`<span class="pill"><strong>${x.score}</strong> ${(x.prob*100).toFixed(0)}%</span>`).join('')}
                ${bestTg.range ? `<span class="pill">总进球 <strong>${bestTg.range}</strong></span>` : ''}
                ${injCnt > 0 ? `<span class="tag-inj">🏥 伤停${injCnt}人</span>` : ''}
              </div>
              <div class="pill-row">
                <span class="pill">预计进球(xG) ${p.final_home_xg.toFixed(2)}:${p.final_away_xg.toFixed(2)}</span>
                <span class="pill" style="${flags.isOu25?'border-color:#f59e0b;color:#fde047;':''}">大2.5球 <strong>${((p.over_25_prob||0)*100).toFixed(0)}%</strong></span>
                ${dc['1X'] && dc['X2'] ? `<span class="pill" style="border-color:#38bdf8;color:#7dd3fc;">2选1 ${p.final_prob_home>=p.final_prob_away ? `主不败(1X) ${(dc['1X']*100).toFixed(0)}%` : `客不败(X2) ${(dc['X2']*100).toFixed(0)}%`}</span>` : ''}
                ${lot.recommended_handicap ? `<span class="pill">🎯 ${lot.recommended_handicap.label} ${(lot.recommended_handicap.prob*100).toFixed(0)}%</span>` : ''}
                ${p.recommended_outcome === 'D' ? `<span class="tag-upset">⚖️ 平局单挑</span>` : ''}
                ${ev ? `<span class="pill" style="border-color:#22c55e;color:#4ade80;">💎 ${ev.label}正EV</span>` : ''}
              </div>
              ${c && c.play_advice ? `<div style="font-size:11px;color:#e2e8f0;margin-top:4px;">${c.play_advice}</div>` : ''}
            ` : `<div style="font-size:12px;color:var(--muted);">云端将在赛前自动补全三层量化预测与热力图</div>`}
          </div>
        `;
      }).join('');
    }

    function renderOddsSvg(hist) {
      if (!hist || hist.length < 2) return `<div style="font-size:12px;color:var(--muted);">已抓拍 ${hist?hist.length:0} 次盘口快照</div>`;
      const w = 520, h = 135, pad = 22;
      const xs = hist.map((_, i) => pad + (i / (hist.length - 1)) * (w - pad * 2));
      const yFor = p => h - pad - p * (h - pad * 2);
      const pOf = k => hist.map((pt, i) => `${i===0?'M':'L'}${xs[i].toFixed(1)},${yFor(pt[k]||0).toFixed(1)}`).join(' ');
      return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:135px;background:#0a1120;border-radius:8px;border:1px solid var(--border);">
        <line x1="${pad}" y1="${yFor(0.5)}" x2="${w-pad}" y2="${yFor(0.5)}" stroke="#1e293b" stroke-dasharray="4 4"/>
        <path d="${pOf('home_implied')}" fill="none" stroke="#3b82f6" stroke-width="2.5"/>
        <path d="${pOf('draw_implied')}" fill="none" stroke="#94a3b8" stroke-width="2"/>
        <path d="${pOf('away_implied')}" fill="none" stroke="#f97316" stroke-width="2.5"/>
        <text x="${pad}" y="15" fill="#3b82f6" font-size="11">● 主胜</text>
        <text x="${pad+65}" y="15" fill="#94a3b8" font-size="11">● 平局</text>
        <text x="${pad+125}" y="15" fill="#f97316" font-size="11">● 客胜</text>
      </svg>`;
    }

    function openSheet(mid) {
      const m = DATA.matches.find(x => x.match_id === mid);
      if (!m) return;
      const p = m.prediction;
      const sheet = document.getElementById('sheet');
      if (!p) {
        sheet.innerHTML = `<div class="sheet-head"><strong>${m.home_team_cn} vs ${m.away_team_cn}</strong><button class="btn" onclick="closeSheet()">关闭</button></div><div class="box">该场尚未到预测窗口，云端会自动更新。</div>`;
        document.getElementById('modal').classList.add('open');
        return;
      }
      const lot = p.lottery || {};
      const rm1 = lot.handicap_minus1 || {};
      const rp1 = lot.handicap_plus1 || {};
      const dc = lot.double_chance || {};
      const tg = lot.total_goals || {};
      const hm = lot.heatmap_5x5 || [];
      const ev = p.value_ev || {};
      const ni = p.news_injuries || {};
      const l5 = ni.last_five || {};
      const gi = m.gpt_intel || null;
      const giBadge = gi ? (gi.risk_level === 'HIGH' ? `<span class="pill" style="border-color:rgba(239,68,68,.55);color:#f87171;font-weight:700;">高危预警</span>` : (gi.risk_level === 'LOW' ? `<span class="tag-val">低风险</span>` : `<span class="tag-upset">中风险留意</span>`)) : '';
      const giHtml = gi ? `
        <div class="box" style="border-color:rgba(56,189,248,.48);background:linear-gradient(135deg,rgba(14,165,233,.09),rgba(15,23,42,.95));">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
            <h4 style="margin:0;color:#7dd3fc;">🤖 GPT 情报风控官（只读参考 · 封冻期不动底盘）</h4>
            ${giBadge}
          </div>
          <div style="font-size:13px;font-weight:800;color:#fff;margin-bottom:6px;">${gi.headline || ''}</div>
          ${(gi.watch_points||[]).length ? `<div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">${gi.watch_points.map(x=>`<div>• ${x}</div>`).join('')}</div>` : ''}
          ${gi.cold_water ? `<div style="font-size:12px;padding:7px 9px;border-radius:8px;background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.38);color:#fca5a5;"><strong>🧊 翻车暗雷提醒：</strong>${gi.cold_water}</div>` : ''}
          <div style="font-size:10px;color:var(--muted);margin-top:5px;">引擎通道：${gi.provider || 'GPT'} · 更新于 ${(gi.updated_at||'').slice(0,16).replace('T',' ')} UTC</div>
        </div>` : '';

      const v30m = lot.v30_meta || null;
      const v30AnchorHtml = (v30m && v30m.anchor_weight > 0) ? `
        <div style="margin-top:8px;padding:7px 9px;border-radius:8px;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.30);font-size:11px;line-height:1.55;">
          <strong style="color:#7dd3fc;">📐 v3.0 市场贝叶斯锚定明细（锚定权重 ${Math.round(v30m.anchor_weight*100)}%）</strong><br/>
          • 锚定前纯数理底盘：主 ${(v30m.raw_prob_home*100).toFixed(1)}% / 平 ${(v30m.raw_prob_draw*100).toFixed(1)}% / 客 ${(v30m.raw_prob_away*100).toFixed(1)}%（xG ${Number(v30m.raw_home_xg||0).toFixed(2)}:${Number(v30m.raw_away_xg||0).toFixed(2)}）<br/>
          • 全球市场去水隐含：主 ${((p.market_prob_home||0)*100).toFixed(1)}% / 平 ${((p.market_prob_draw||0)*100).toFixed(1)}% / 客 ${((p.market_prob_away||0)*100).toFixed(1)}%<br/>
          • v3.0 融合终判：主 ${(p.final_prob_home*100).toFixed(1)}% / 平 ${(p.final_prob_draw*100).toFixed(1)}% / 客 ${(p.final_prob_away*100).toFixed(1)}%（xG ${p.final_home_xg.toFixed(2)}:${p.final_away_xg.toFixed(2)}）
        </div>` : '';

      sheet.innerHTML = `
        <div class="sheet-head">
          <div>
            <div style="font-size:12px;color:var(--accent);display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:4px;">${renderLgBadge(m.league_code, m.league_name)} <span>北京时间 ${m.kickoff_bjt} · ${m.venue||''}</span></div>
            <div style="font-size:18px;font-weight:800;">${m.home_team_cn} vs ${m.away_team_cn}</div>
          </div>
          <button class="btn" onclick="closeSheet()">✕ 关闭</button>
        </div>

        <div class="box">
          <h4>🎯 综合研判（${p.confidence.stars} 把握度 ${p.confidence.score.toFixed(0)}分 · ${p.confidence.tier}）</h4>
          <div style="font-size:13px;color:#38bdf8;font-weight:700;margin-bottom:6px;">${p.confidence.play_advice || ''}</div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">排序理由：${p.confidence.reason}</div>
          <div style="font-size:13px;margin-bottom:6px;">
            <strong>胜负概率：</strong>主胜 ${(p.final_prob_home*100).toFixed(1)}% / 平局 ${(p.final_prob_draw*100).toFixed(1)}% / 客胜 ${(p.final_prob_away*100).toFixed(1)}%（看好 <strong>${OUT_ZH[p.recommended_outcome]}</strong>）
          </div>
          <div style="font-size:12px;color:var(--accent);">${p.traffic_note || ''}</div>
          ${v30AnchorHtml}
        </div>
        ${giHtml}

        <div class="box">
          <h4>🎫 常见体彩玩法概率 & 赔率性价比（硬核单选，不写双选和稀泥）</h4>
          <div class="pill-row">
            ${rm1.win !== undefined ? `<span class="pill">让球(-1)：主赢2球+ ${(rm1.win*100).toFixed(0)}% / 刚好赢1球 ${(rm1.draw*100).toFixed(0)}% / 主不胜 ${(rm1.lose*100).toFixed(0)}%</span>` : ''}
            ${rp1.win !== undefined ? `<span class="pill">受让(+1)：主不输 ${(rp1.win*100).toFixed(0)}% / 客刚好赢1球 ${(rp1.draw*100).toFixed(0)}% / 客赢2球+ ${(rp1.lose*100).toFixed(0)}%</span>` : ''}
          </div>
          <div class="pill-row">
            ${Object.entries(tg).map(([k,v])=>`<span class="pill">全场共进${k}球 <strong>${(v*100).toFixed(0)}%</strong></span>`).join('')}
          </div>
          <div style="font-size:12px;color:#4ade80;margin:6px 0;">${ev.summary || ''}</div>
          ${hm.length ? `
            <div style="font-size:12px;color:var(--muted);margin:6px 0 4px;">所有常见比分概率表（越亮越容易踢出，横排=主队进球，竖排=客队进球）</div>
            <table>
              <thead><tr><th></th><th style="text-align:center;">客0</th><th style="text-align:center;">客1</th><th style="text-align:center;">客2</th><th style="text-align:center;">客3</th><th style="text-align:center;">客4</th></tr></thead>
              <tbody>${hm.map((row,i)=>`<tr><th>主${i}</th>${row.map(v=>`<td style="text-align:center;background:rgba(56,189,248,${Math.min(0.85,v*5.5).toFixed(2)});color:#fff;">${(v*100).toFixed(1)}%</td>`).join('')}</tr>`).join('')}</tbody>
            </table>` : ''}
        </div>

        <div class="box">
          <h4>📰 情报速览（近5场 / 体能 / 天气 / 裁判）</h4>
          <div style="font-size:12px;display:grid;gap:5px;">
            <div>• 近5场：${m.home_team_cn} [${l5.home||'暂缺'}] vs ${m.away_team_cn} [${l5.away||'暂缺'}]</div>
            <div>• 多线体能：${(p.fatigue&&p.fatigue.summary)||'-'}</div>
            <div>• 球场天气：${(p.weather&&p.weather.summary)||'-'}</div>
            <div>• 主裁判：${(p.referee&&p.referee.summary)||'-'}</div>
            ${(ni.injuries&&ni.injuries.length)?`<div>• 官方伤停：${ni.injuries.join('、')}</div>`:''}
          </div>
        </div>

        <div class="box">
          <h4>📈 盘口走势快照</h4>
          <div style="font-size:12px;margin-bottom:6px;">${p.odds_trend_note || ''}</div>
          ${renderOddsSvg(m.odds_history)}
        </div>

        ${p.media_article ? `
          <div class="box">
            <h4>✍️ 自媒体赛前长文草稿</h4>
            <textarea id="mDraft" readonly>${p.media_article}</textarea>
            <button class="btn btn-green" style="margin-top:6px;" onclick="navigator.clipboard.writeText(document.getElementById('mDraft').value).then(()=>alert('已复制到手机剪贴板！'))">📋 一键复制全文</button>
          </div>` : ''}
      `;
      document.getElementById('modal').classList.add('open');
    }

    function closeSheet() { document.getElementById('modal').classList.remove('open'); }

    function renderReviews() {
      const rs = DATA.reviews.summary;
      const allItems = DATA.reviews.items || [];
      if (!rs || !rs.total) {
        document.getElementById('revSummary').textContent = '暂无已完场复盘记录';
        return;
      }

      const uclItemsAll = allItems.filter(r => r.league_code === 'UCL');
      const top5ItemsAll = allItems.filter(r => r.league_code !== 'UCL');
      if (document.getElementById('rcAll')) document.getElementById('rcAll').textContent = `(${allItems.length})`;
      if (document.getElementById('rcUcl')) document.getElementById('rcUcl').textContent = `(${uclItemsAll.length})`;
      if (document.getElementById('rcTop5')) document.getElementById('rcTop5').textContent = `(${top5ItemsAll.length})`;

      const fmtParlayPill = (t) => {
        const miss = t.misses ?? (t.days - t.hits);
        const money = t.profit != null
          ? ` · 投${t.stake ?? t.days*100}返${t.payout ?? (t.days*100+t.profit)} · 净<strong style="color:${t.profit>=0?'#4ade80':'#f87171'};">${t.profit>=0?'+':''}${t.profit}元</strong>`
          : '';
        return `<span class="pill" style="border-color:${t.profit!=null?(t.profit>=0?'#22c55e':'#ef4444'):'var(--border)'};">${t.name}：<strong>${t.hits}红${miss}黑(${(t.acc*100).toFixed(0)}%)</strong>${money}</span>`;
      };

      const renderCompBox = (title, cls, st, prObj, extraHtml = '') => {
        if (!st) return '';
        const prList = (prObj && prObj.totals) || [];
        return `
          <div class="comp-card ${cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
              <strong style="font-size:14px;color:${cls==='ucl'?'#fde047':'#38bdf8'};">${title}（共 ${st.total} 场）</strong>
              ${st.flat_profit != null ? `<span class="pill" style="border-color:${st.flat_profit>=0?'#22c55e':'#ef4444'};">单场均注100元 <strong style="color:${st.flat_profit>=0?'#4ade80':'#f87171'};">${st.flat_profit>=0?'+':''}${st.flat_profit}元 (ROI ${st.flat_roi>=0?'+':''}${st.flat_roi}%)</strong></span>` : ''}
            </div>
            <div style="font-size:12px;margin-bottom:6px;">
              单选(3选1)命中 <strong>${st.hits}/${st.total} (${(st.acc*100).toFixed(1)}%)</strong> ·
              前3比分(Top3) <strong>${st.top3_hits}/${st.total} (${(st.top3_acc*100).toFixed(1)}%)</strong>（首选直中 <strong>${st.exact_top1_hits}</strong> 场）
            </div>
            ${extraHtml}
            ${prList.length ? `<div style="margin-top:6px;padding-top:6px;border-top:1px dashed rgba(255,255,255,.15);"><div style="font-size:11px;color:var(--muted);margin-bottom:4px;">🧩 配串独立战绩（必须全中才算红，错1场返0元亏100）</div><div class="pill-row">${prList.map(fmtParlayPill).join('')}</div></div>` : ''}
          </div>`;
      };

      const lgStats = rs.league_stats || {};
      const top5Pills = ['EPL','LALIGA','SERIEA','BUNDESLIGA','LIGUE1']
        .filter(c => lgStats[c])
        .map(c => {
          const s = lgStats[c];
          const pf = s.flat_profit != null ? ` ${s.flat_profit>=0?'+':''}${s.flat_profit}元` : '';
          return `<span class="pill" style="cursor:pointer;" onclick="setRevScope('${c}', document.querySelector('#revScopeBar [data-rscope=${c}]'))">${renderLgBadge(c, s.league_name, true)} <strong>${s.hits}/${s.total}(${(s.acc*100).toFixed(0)}%)</strong><span style="color:${(s.flat_profit||0)>=0?'#4ade80':'#f87171'};">${pf}</span></span>`;
        }).join('');

      const uclBox = renderCompBox('⭐ 欧冠专属实盘复盘', 'ucl', rs.ucl_summary, rs.parlay_review_ucl);
      const top5Box = renderCompBox('🌍 五大联赛实盘复盘', 'top5', rs.top5_summary, rs.parlay_review_top5, top5Pills ? `<div class="pill-row">${top5Pills}</div>` : '');

      const auditDate = rs.audit_start_date || '2026-12-12';
      const auditEnd = rs.audit_end_date || '2026-12-25';
      const prevAuditDate = rs.prev_audit_start_date || '2026-12-01';
      const as = rs.audit_summary;
      const aes = rs.audit_exec_summary;
      const pas = rs.prev_audit_summary;
      const bs = rs.beta_summary;
      const exs = rs.executable_summary;
      const auditBanner = `
        <div style="margin:8px 0;padding:9px 11px;border-radius:9px;background:rgba(16,185,129,.10);border:1px solid rgba(16,185,129,.42);font-size:12px;line-height:1.65;">
          <div>
            <strong style="color:#34d399;">🔒 v3.0 新公开实盘公证期（${auditDate} ~ ${auditEnd} · 参数封冻 14 天）</strong>：
            ${as ? `已公证 <strong>${as.total}</strong> 场 · 全量命中 <strong>${as.hits}/${as.total} (${(as.acc*100).toFixed(1)}%)</strong>${as.flat_profit!=null ? ` · 均注100元 <strong style="color:${as.flat_profit>=0?'#4ade80':'#f87171'};">${as.flat_profit>=0?'+':''}${as.flat_profit}元 (ROI ${as.flat_roi>=0?'+':''}${as.flat_roi}%)</strong>` : ''}${aes ? ` ｜ 🎯精选单 <strong>${aes.hits}/${aes.total} (${(aes.acc*100).toFixed(1)}%)</strong>${aes.flat_profit!=null?` (<strong style="color:${aes.flat_profit>=0?'#4ade80':'#f87171'};">${aes.flat_profit>=0?'+':''}${aes.flat_profit}元</strong>)`:''}` : ''}` : '今日起正式启跑（市场贝叶斯锚定 + 5h 提前锁单，零事后篡改，全部前序历史账本完整保留）'}
          </div>
          <div style="margin-top:4px;color:var(--muted);font-size:11px;">
            ${pas ? `📜 前序 v2.5 公证归档(${prevAuditDate}~12-11)：${pas.hits}/${pas.total}(${(pas.acc*100).toFixed(1)}%)${pas.flat_profit!=null?` · ${pas.flat_profit>=0?'+':''}${pas.flat_profit}元(ROI ${pas.flat_roi}%)`:''}` : ''}
            ${bs ? ` &nbsp;|&nbsp; 🧪 内测期(11-25~11-30)：${bs.hits}/${bs.total}(${(bs.acc*100).toFixed(1)}%)${bs.flat_profit!=null?` · ${bs.flat_profit>=0?'+':''}${bs.flat_profit}元`:''}` : ''}
          </div>
        </div>
        <div style="margin:6px 0 8px;padding:7px 11px;border-radius:8px;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.28);font-size:12px;display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
          ${exs ? `<span>🎯 <strong>全期可执行精选单(🟢≥60分)</strong>：<strong>${exs.hits}/${exs.total} (${(exs.acc*100).toFixed(1)}%)</strong>${exs.flat_profit!=null?` · 均注100元 <strong style="color:${exs.flat_profit>=0?'#4ade80':'#f87171'};">${exs.flat_profit>=0?'+':''}${exs.flat_profit}元 (ROI ${exs.flat_roi>=0?'+':''}${exs.flat_roi}%)</strong>`:''}</span>` : ''}
          ${rs.ou25_acc != null ? `<span>⚽ <strong>大小球 O/U 2.5</strong>：<strong>${rs.ou25_hits}/${rs.ou25_total} (${(rs.ou25_acc*100).toFixed(1)}%)</strong>${rs.ou25_featured_total ? `（🔥大2.5精选 ${rs.ou25_featured_hits}/${rs.ou25_featured_total} · ${(rs.ou25_featured_acc*100).toFixed(0)}%）` : ''}</span>` : ''}
          ${rs.double_chance_acc != null ? `<span>🛡️ <strong>2选1双选不败</strong>：<strong>${rs.double_chance_hits}/${rs.total} (${(rs.double_chance_acc*100).toFixed(1)}%)</strong></span>` : ''}
        </div>`;

      let summaryHtml = `
        <div>全站累计复盘 <strong>${rs.total}</strong> 场 | 单选(3选1)命中 <strong>${rs.outcome_hits}/${rs.total} (${(rs.outcome_acc*100).toFixed(1)}%)</strong> |
        前3比分(Top3) <strong>${rs.top3_hits} 场 (${(rs.top3_acc*100).toFixed(1)}%)</strong>
        ${rs.flat_profit != null ? ` | 单场均注100元 <strong style="color:${rs.flat_profit>=0?'#4ade80':'#f87171'};">${rs.flat_profit>=0?'+':''}${rs.flat_profit}元 (ROI ${rs.flat_roi>=0?'+':''}${rs.flat_roi}%)</strong>` : ''}</div>
        ${auditBanner}
      `;
      if (curRevScope === 'ALL') {
        summaryHtml += `<div class="comp-split-grid">${uclBox}${top5Box}</div>`;
      } else if (curRevScope === 'UCL') {
        summaryHtml += `<div style="margin-top:8px;">${uclBox || '<div style="color:var(--muted);">暂无欧冠复盘记录</div>'}</div>`;
      } else if (curRevScope === 'TOP5') {
        summaryHtml += `<div style="margin-top:8px;">${top5Box || '<div style="color:var(--muted);">暂无五大联赛复盘记录</div>'}</div>`;
      } else if (lgStats[curRevScope]) {
        const s = lgStats[curRevScope];
        summaryHtml += `<div style="margin-top:8px;">${renderCompBox(`${LG_META[curRevScope]?.icon||''} ${s.league_name}专属实盘复盘`, 'top5', s, null)}</div>`;
      }
      document.getElementById('revSummary').innerHTML = summaryHtml;

      const attrZh = { ACCURATE: '✅ 准确猜中', VARIANCE_LUCK: '🎲 场面占优/前75分钟红牌', MODEL_OR_INTEL_MISS: '❌ 模型/情报需改进' };
      const filteredItems = allItems.filter(r => {
        if (curRevScope === 'ALL') return true;
        if (curRevScope === 'UCL') return r.league_code === 'UCL';
        if (curRevScope === 'TOP5') return r.league_code !== 'UCL';
        return r.league_code === curRevScope;
      });

      if (!filteredItems.length) {
        document.getElementById('revCards').innerHTML = `<div class="box" style="text-align:center;color:var(--muted);">当前赛事筛选下暂无已完场复盘记录</div>`;
        return;
      }

      // 按【比赛日 + 欧冠/五大联赛】独立分组，绝不把欧冠和五大联赛混在同一天卡片里！
      const prUclByDay = (rs.parlay_review_ucl && rs.parlay_review_ucl.by_day) || {};
      const prTop5ByDay = (rs.parlay_review_top5 && rs.parlay_review_top5.by_day) || {};
      const blockMap = {};
      filteredItems.forEach(r => {
        const day = (r.kickoff_bjt || r.reviewed_at || '未知日期').slice(0, 10);
        const isUcl = r.league_code === 'UCL';
        const key = `${day}__${isUcl ? '0_UCL' : '1_TOP5'}`;
        if (!blockMap[key]) blockMap[key] = { day, isUcl, items: [] };
        blockMap[key].items.push(r);
      });
      const blocks = Object.values(blockMap).sort((a, b) => {
        if (b.day !== a.day) return b.day.localeCompare(a.day);
        return (a.isUcl ? 0 : 1) - (b.isUcl ? 0 : 1);
      });

      document.getElementById('revCards').innerHTML = blocks.map(blk => {
        const { day, isUcl } = blk;
        const dayItems = blk.items.sort((a, b) => (b.confidence_score || 0) - (a.confidence_score || 0));
        const dHits = dayItems.filter(x => x.outcome_hit).length;
        const dAcc = (dHits / dayItems.length * 100).toFixed(1);
        const dProfitArr = dayItems.filter(x => x.flat_profit != null);
        const dProfit = dProfitArr.length ? dProfitArr.reduce((s, x) => s + x.flat_profit, 0) : null;
        const showParlays = (curRevScope === 'ALL' || curRevScope === 'UCL' || curRevScope === 'TOP5');
        const dayParlays = showParlays ? ((isUcl ? prUclByDay[day] : prTop5ByDay[day]) || []) : [];

        const dayParlayHtml = dayParlays.length ? `
          <div class="parlay-wrap" style="margin-bottom:10px;border-color:${isUcl?'rgba(250,204,21,.50)':'rgba(168,85,247,.38)'};">
            <div style="font-size:13px;font-weight:800;color:${isUcl?'#fde047':'#d8b4fe'};margin-bottom:8px;">🧩 ${day} ${isUcl?'⭐ 欧冠专属':'🌍 五大联赛'}配串核对（必须全中才算红，错1场返0元亏100）</div>
            <div class="parlay-grid">
              ${dayParlays.map(pl => `
                <div class="parlay-card" style="border-color:${pl.hit?'rgba(34,197,94,.55)':'rgba(239,68,68,.40)'};">
                  <div class="parlay-title">
                    <span>${pl.icon} ${pl.name}${pl.locked ? ' <span class="lg-tag">🔒原单锁死</span>' : ''}</span>
                    <span>
                      <strong style="color:${pl.hit?'#4ade80':'#f87171'};">${pl.hit?'✅ 全中红单':`❌ 错${pl.miss_legs ?? 1}场·返0元`}</strong>
                      ${pl.combined_odds ? `<span class="pill" style="margin-left:4px;">${pl.combined_odds}倍</span>` : ''}
                      ${pl.profit != null ? `<strong style="margin-left:5px;color:${pl.profit>=0?'#4ade80':'#f87171'};">${pl.profit>=0?'+':''}${pl.profit}元</strong>` : ''}
                    </span>
                  </div>
                  ${pl.legs.map(lg => `
                    <div class="parlay-leg" style="cursor:default;">
                      <div>${renderLgBadge(lg.league_code, lg.league, true)} <strong>${lg.match}</strong> <span style="color:var(--muted);font-size:11px;">(${lg.conf}分)</span></div>
                      <div style="white-space:nowrap;"><span>${lg.pick}</span> → <strong style="color:${lg.hit?'#4ade80':'#f87171'};">${lg.score} ${lg.hit?'对':'错'}</strong></div>
                    </div>
                  `).join('')}
                </div>
              `).join('')}
            </div>
          </div>` : '';

        const phaseBadge = day >= auditDate
          ? `<span class="tag-val" style="margin-left:6px;">🔒v3.0公证期</span>`
          : (day >= prevAuditDate
              ? `<span class="pill" style="margin-left:6px;color:#fbbf24;border-color:rgba(245,158,11,.4);">📜v2.5前序归档</span>`
              : `<span class="pill" style="margin-left:6px;color:var(--muted);">🧪内测调参期</span>`);

        return `
          <div class="day-group">
            <div class="day-head ${isUcl ? 'ucl-head' : ''}">
              <span>${isUcl ? `⭐ 欧冠专属复盘 · ${day}` : `🌍 五大联赛复盘 · ${day}`}${phaseBadge} <span style="font-size:11px;font-weight:500;opacity:.85;">（按赛前把握度从高到低）</span></span>
              <span style="font-size:12px;font-weight:700;color:${isUcl?'#fde047':'var(--accent)'};">
                当日命中 <strong>${dHits}/${dayItems.length} (${dAcc}%)</strong>
                ${dProfit != null ? ` · 单场均注100元 <strong style="color:${dProfit>=0?'#4ade80':'#f87171'};">${dProfit>=0?'+':''}${dProfit.toFixed(1)}元</strong>` : ''}
              </span>
            </div>
            ${dayParlayHtml}
            ${dayItems.map((r, idx) => {
              const outPill = r.outcome_hit
                ? `<span class="tag-val">胜平负 ✅猜中</span>`
                : `<span class="pill" style="border-color:rgba(239,68,68,.55);color:#f87171;font-weight:700;">胜平负 ❌未中${r.attribution_type==='VARIANCE_LUCK'?'(🎲运气/红牌)':''}</span>`;
              const scorePill = r.exact_top1_hit
                ? `<span class="tag-upset" style="border-color:#facc15;color:#fde047;">🎯 第1首选比分直中</span>`
                : (r.top3_score_hit
                    ? `<span class="tag-upset">🎯 前3比分猜中</span>`
                    : `<span class="pill" style="border-color:rgba(148,163,184,.4);color:#94a3b8;font-weight:700;">比分 ❌未中</span>`);
              const actSc = `${r.actual_home_score}-${r.actual_away_score}`;
              const top3Pretty = (r.top3_scores||[]).map(x => x.score === actSc ? `<strong style="color:#4ade80;text-decoration:underline;">${x.score}✓</strong>` : x.score).join(' / ');
              return `
              <div class="box card-lg-${r.league_code}">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px;flex-wrap:wrap;">
                  <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                    ${renderLgBadge(r.league_code, r.league_name)}
                    <span class="lg-tag">No.${idx+1} · ${(r.confidence_score||0).toFixed(0)}分</span>
                    <strong style="font-size:15px;">${r.home_team_cn} <span style="color:${r.outcome_hit?'#4ade80':'#f87171'};">${actSc}</span> ${r.away_team_cn}</strong>
                  </div>
                  <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">${outPill}${scorePill}</div>
                </div>
                <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">
                  北京时间 ${r.kickoff_bjt || ''} · 主推单选 <strong style="color:#fff;">${OUT_ZH[r.recommended_outcome]}${r.used_odds ? ` @${r.used_odds}` : ''}</strong>
                  ${r.flat_profit != null ? ` · 均注100元 <strong style="color:${r.flat_profit>=0?'#4ade80':'#f87171'};">${r.flat_profit>=0?'+':''}${r.flat_profit}元</strong>` : ''}
                  · 赛前前3比分：${top3Pretty || '-'}（${r.exact_top1_hit?'🎯第1首选直中':(r.top3_score_hit?'🎯命中前3':'❌未中')}）
                </div>
                <div style="font-size:12px;">${r.root_cause_analysis}</div>
                <div style="font-size:11px;color:var(--accent);margin-top:4px;">建议：${r.tuning_suggestion||'-'}</div>
              </div>`;
            }).join('')}
          </div>
        `;
      }).join('');
    }

    function renderBacktest() {
      const bt = DATA.backtest;
      if (!bt) { document.getElementById('btWrap').innerHTML = '<div class="box">暂无回测数据</div>'; return; }
      const rawMap = (bt.details && bt.details.league_summaries) || {};
      const lb = (bt.details && bt.details.light_breakdown) || {};
      const order = ['UCL', 'EPL', 'LALIGA', 'SERIEA', 'BUNDESLIGA', 'LIGUE1'];
      const lgs = Object.entries(rawMap)
        .map(([k, v]) => ({ league_code: v.league_code || k, ...v }))
        .sort((a, b) => (order.indexOf(a.league_code) === -1 ? 99 : order.indexOf(a.league_code)) - (order.indexOf(b.league_code) === -1 ? 99 : order.indexOf(b.league_code)));
      const lbHtml = Object.keys(lb).length ? `
        <div class="box">
          <h4>🚦 v3.0 红绿灯分层验准（验证绿灯 > 黄灯 > 红灯严格单调性）</h4>
          <table>
            <thead><tr><th>灯色分档</th><th>样本</th><th>胜平负命中</th><th>真实赔率均注100元</th><th>回报率 ROI</th></tr></thead>
            <tbody>${['GREEN','YELLOW','RED'].filter(k=>lb[k]).map(k=>{
              const x = lb[k];
              return `<tr><td><span class="light-${k}">${LIGHT_ZH[k]||k}</span></td><td>${x.total}</td><td><strong>${(x.acc*100).toFixed(1)}%</strong> (${x.hits}/${x.total})</td><td style="color:${(x.profit||0)>=0?'#4ade80':'#f87171'};">${x.profit!=null?(x.profit>=0?'+':'')+x.profit+'元':'-'}</td><td style="color:${(x.roi||0)>=0?'#4ade80':'#f87171'};">${x.roi!=null?(x.roi>=0?'+':'')+x.roi+'%':'-'}</td></tr>`;
            }).join('')}</tbody>
          </table>
        </div>` : '';
      document.getElementById('btWrap').innerHTML = `
        <div class="box">
          <h4>🏆 v3.0 欧冠 + 五大联赛无作弊滚动回测（${bt.date_from} ~ ${bt.date_to}，共 ${bt.total_matches} 场）</h4>
          <div class="pill-row">
            <span class="pill">v3.0 锚定命中 <strong>${(bt.outcome_accuracy*100).toFixed(1)}%</strong></span>
            <span class="pill">机构赔率基准 <strong>${bt.market_accuracy?(bt.market_accuracy*100).toFixed(1)+'%':'-'}</strong></span>
            <span class="pill">Top3比分命中 <strong>${(bt.top3_score_accuracy*100).toFixed(1)}%</strong></span>
            ${bt.details && bt.details.ou25_acc != null ? `<span class="pill">大小球 O/U 2.5 <strong>${(bt.details.ou25_acc*100).toFixed(1)}%</strong></span>` : ''}
            ${bt.details && bt.details.flat_roi != null ? `<span class="pill">全量均注ROI <strong style="color:${bt.details.flat_roi>=0?'#4ade80':'#f87171'};">${bt.details.flat_roi>=0?'+':''}${bt.details.flat_roi}%</strong></span>` : ''}
            <span class="pill">概率误差 Brier <strong>${bt.brier_score}</strong></span>
          </div>
        </div>
        ${lbHtml}
        <div class="box">
          <h4>🌍 分赛事回测明细（⭐ 欧冠与五大联赛同台验准）</h4>
          <table>
            <thead><tr><th>赛事</th><th>样本</th><th>胜平负命中</th><th>前3比分(Top3)命中</th><th>概率精准度(Brier·越小越准)</th></tr></thead>
            <tbody>${lgs.map(x=>`<tr style="${x.league_code==='UCL'?'background:rgba(109,40,217,.18);':''}"><td>${renderLgBadge(x.league_code, x.league_name, true)}</td><td>${x.total}</td><td><strong>${(x.outcome_acc*100).toFixed(1)}%</strong></td><td>${(x.top3_acc*100).toFixed(1)}%</td><td>${x.brier}</td></tr>`).join('')}</tbody>
          </table>
        </div>
      `;
    }

    boot();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    print(json.dumps(export_static_site(), ensure_ascii=False, indent=2))
