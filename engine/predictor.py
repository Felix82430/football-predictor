"""
三层混合预测编排引擎（核心大脑）
第 1 层：70% 客观数理底盘（Dixon-Coles 模型 + 预期进球 xG 融合 + 实时 ELO）
第 2 层：30% 动态情报修正（自动接入多线体能/极端天气/异常裁判触发器 + AI 情报官封顶加减分明细账）
第 3 层：市场赔率去水校准 + 盘口走势快照分析 + 🟢🟡🔴红绿灯体检
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pandas as pd

from config import (
    DATA_DIR,
    INTEL_LIMITS,
    MARKET_TRAFFIC_LIGHT,
    MODEL_VERSION_LABEL,
    TOTAL_INTEL_CAP,
    V30_ANCHOR_WEIGHT_TOP5,
    V30_ANCHOR_WEIGHT_UCL_CROSS,
    V30_ANCHOR_WEIGHT_UCL_TOP5,
    V30_EXEC_MIN_SCORE,
    load_settings,
)
from data_sources.espn_client import fetch_event_summary
from data_sources.football_data_client import (
    build_referee_profiles,
    load_all_top5_history,
)
from data_sources.understat_client import estimate_xg_from_shots, fetch_league_team_xg
from data_sources.weather_client import fetch_match_weather
from database import (
    get_conn,
    get_odds_history,
    now_iso,
    save_prediction,
)
from engine.article_generator import generate_media_article
from engine.dixon_coles import DixonColesModel, build_score_matrix
from engine.elo_rating import compute_elo_ratings, compute_rest_and_fatigue, elo_to_expected_goals
from engine.market_math import compute_ev_and_kelly, invert_market_to_expected_goals

MANUAL_INTEL_PATH = DATA_DIR / "manual_intel.json"
LAST_STARTERS_PATH = DATA_DIR / "last_starters.json"


def _load_last_starters() -> Dict[str, List[str]]:
    if not LAST_STARTERS_PATH.exists():
        return {}
    try:
        return json.loads(LAST_STARTERS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_last_starters(data: Dict[str, List[str]]) -> None:
    LAST_STARTERS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_lineup_rotation(
    home_team: str,
    away_team: str,
    home_cn: str,
    away_cn: str,
    current_starters: Dict[str, List[str]],
) -> Optional[Dict[str, Any]]:
    """
    v1.9 0成本临场首发轮换自动检测（Lineup Stability，门槛从 4 人调灵敏至 3 人）：
    将赛前1小时官宣的 11 人首发与球队上一场 11 人首发自动对比；
    若单队轮换 >= 3 名主力，自动扣减攻防修正分并触发红绿灯降档预警！
    """
    if not current_starters:
        return None
    saved = _load_last_starters()
    h_delta = 0.0
    a_delta = 0.0
    notes: List[str] = []
    updated = False

    for team, cn, is_home in ((home_team, home_cn, True), (away_team, away_cn, False)):
        cur_list = current_starters.get(team) or []
        if len(cur_list) < 9:
            continue
        prev_list = saved.get(team) or []
        if len(prev_list) >= 9:
            prev_set = set(prev_list)
            cur_set = set(cur_list)
            changed = len(cur_set - prev_set)
            if changed >= 3:
                # 3人=-3.0%, 4人=-5.5%, 5人=-8.0%, 6人=-10.5%, 封顶 -12%
                pen = -min(0.12, round(0.03 + (changed - 3) * 0.025, 3))
                if is_home:
                    h_delta = pen
                else:
                    a_delta = pen
                notes.append(f"⚠️ {cn}临场轮换告警（相比上场换了 {changed} 名主力，小心留力或残阵翻车）")
        if cur_list != prev_list:
            saved[team] = cur_list[:11]
            updated = True

    if updated:
        _save_last_starters(saved)

    if not notes:
        return None
    return {
        "category": "injuries_lineup",
        "home_delta": h_delta,
        "away_delta": a_delta,
        "reason": "；".join(notes),
        "source_name": "自动临场首发轮换对比",
        "source_url": "",
    }


def load_manual_intel(match_id: str) -> List[Dict[str, Any]]:
    """从纯文本 JSON 读取人工/AI 情报账单（彻底避免本地与云端二进制数据库合并冲突）"""
    if not MANUAL_INTEL_PATH.exists():
        return []
    try:
        data = json.loads(MANUAL_INTEL_PATH.read_text(encoding="utf-8"))
        return list(data.get(match_id) or [])
    except Exception:
        return []


def save_manual_intel(match_id: str, items: List[Dict[str, Any]]) -> None:
    data: Dict[str, Any] = {}
    if MANUAL_INTEL_PATH.exists():
        try:
            data = json.loads(MANUAL_INTEL_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    if items:
        data[match_id] = items
    else:
        data.pop(match_id, None)
    MANUAL_INTEL_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class LeagueEngineCache:
    """缓存当前进程内的各联赛历史表、拟合好的 Dixon-Coles 模型、xG 与裁判档案，避免重复计算"""

    def __init__(self) -> None:
        self.all_df: Optional[pd.DataFrame] = None
        self.euro_df: Optional[pd.DataFrame] = None
        self.elo_map: Dict[str, float] = {}
        self.ref_profiles: Dict[str, Dict[str, float]] = {}
        self.league_models: Dict[str, DixonColesModel] = {}
        self.xg_maps: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.proxy_xg: Dict[str, Dict[str, float]] = {}

    def ensure_loaded(self, force_refresh: bool = False) -> None:
        if self.all_df is not None and not force_refresh:
            return
        settings = load_settings()
        xi = float(settings.get("dixon_coles_xi", 0.0065))

        # 五大联赛用于 Dixon-Coles 模型与裁判档案；叠加 6 大欧洲二线联赛用于全欧 ELO
        self.all_df = load_all_top5_history(force_refresh=force_refresh, include_euro_secondary=False)
        self.euro_df = load_all_top5_history(force_refresh=force_refresh, include_euro_secondary=True)

        # v3.0 消灭 Football-Data.co.uk 2~4天更新滞后：把本地数据库最新完场的五大联赛赛果增量并入训练表
        try:
            with get_conn() as conn:
                fin_rows = conn.execute(
                    """
                    SELECT league_code, home_team, away_team, home_score, away_score, kickoff_utc
                    FROM matches
                    WHERE status = 'FINISHED'
                      AND league_code IN ('EPL', 'LALIGA', 'SERIEA', 'BUNDESLIGA', 'LIGUE1')
                      AND home_score IS NOT NULL AND away_score IS NOT NULL
                    """
                ).fetchall()
            if fin_rows and not self.all_df.empty:
                curr_season = str(self.all_df["Season"].iloc[-1]) if "Season" in self.all_df.columns else "2627"
                existing_keys = set(
                    zip(
                        self.all_df["League"].astype(str),
                        self.all_df["HomeTeam"].astype(str),
                        self.all_df["AwayTeam"].astype(str),
                        self.all_df["Date"].dt.strftime("%Y-%m-%d"),
                    )
                )
                extra_rows = []
                for r in fin_rows:
                    d_str = str(r["kickoff_utc"])[:10]
                    # 防止时区±1天重复匹配
                    dt_ts = pd.to_datetime(d_str, errors="coerce")
                    if pd.isna(dt_ts):
                        continue
                    dup = False
                    for off in (-1, 0, 1):
                        chk = (dt_ts + pd.Timedelta(days=off)).strftime("%Y-%m-%d")
                        if (r["league_code"], r["home_team"], r["away_team"], chk) in existing_keys:
                            dup = True
                            break
                    if not dup:
                        extra_rows.append(
                            {
                                "Date": dt_ts,
                                "League": r["league_code"],
                                "HomeTeam": r["home_team"],
                                "AwayTeam": r["away_team"],
                                "FTHG": float(r["home_score"]),
                                "FTAG": float(r["away_score"]),
                                "Season": curr_season,
                                "HY": 0.0, "AY": 0.0, "HR": 0.0, "AR": 0.0,
                                "HF": 0.0, "AF": 0.0, "HS": 0.0, "AS": 0.0,
                                "HST": 0.0, "AST": 0.0, "Referee": "",
                            }
                        )
                if extra_rows:
                    extra_df = pd.DataFrame(extra_rows)
                    self.all_df = pd.concat([self.all_df, extra_df], ignore_index=True).sort_values("Date").reset_index(drop=True)
                    if self.euro_df is not None and not self.euro_df.empty:
                        self.euro_df = pd.concat(
                            [self.euro_df, extra_df[["Date", "League", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "Season"]]],
                            ignore_index=True,
                        ).sort_values("Date").reset_index(drop=True)
        except Exception:
            pass

        self.elo_map = compute_elo_ratings(self.euro_df if not self.euro_df.empty else self.all_df)
        self.ref_profiles = build_referee_profiles(self.all_df)
        self.proxy_xg = estimate_xg_from_shots(self.all_df)

        for lg in ("EPL", "LALIGA", "SERIEA", "BUNDESLIGA", "LIGUE1"):
            sub = self.all_df[self.all_df["League"] == lg] if not self.all_df.empty else pd.DataFrame()
            if len(sub) >= 30:
                self.league_models[lg] = DixonColesModel(xi=xi).fit(sub)
            xg = fetch_league_team_xg(lg)
            if xg:
                self.xg_maps[lg] = xg

    def get_team_xg(self, league_code: str, team: str) -> Optional[Dict[str, float]]:
        if league_code in self.xg_maps and team in self.xg_maps[league_code]:
            return self.xg_maps[league_code][team]
        for lg_xg in self.xg_maps.values():
            if team in lg_xg:
                return lg_xg[team]
        return self.proxy_xg.get(team)


ENGINE_CACHE = LeagueEngineCache()


def evaluate_referee_trigger(referee_name: str, ref_profiles: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """异常裁判触发器：平时严格为0，仅遇到极端严厉哨/宽松哨时预警与微调"""
    if not referee_name:
        return {
            "triggered": False,
            "referee": "待公布",
            "home_delta": 0.0,
            "away_delta": 0.0,
            "summary": "主裁判尚未公布，修正为0",
        }

    key = referee_name.strip().lower()
    prof = ref_profiles.get(key)
    if not prof:
        # 尝试姓氏模糊匹配（如 ESPN 的 'Michael Oliver' vs Football-Data 的 'M Oliver'）
        parts = key.split()
        if len(parts) >= 2:
            short_key = f"{parts[0][0]} {parts[-1]}"
            prof = ref_profiles.get(short_key)
            if not prof:
                for k, v in ref_profiles.items():
                    if k.endswith(" " + parts[-1]) or parts[-1] == k:
                        prof = v
                        break

    if not prof:
        return {
            "triggered": False,
            "referee": referee_name,
            "home_delta": 0.0,
            "away_delta": 0.0,
            "summary": f"主裁判：{referee_name}（历史执法样本不足，默认中性不修正）",
        }

    idx = prof["strictness_index"]
    if idx >= 1.22:
        return {
            "triggered": True,
            "referee": referee_name,
            "profile": prof,
            "home_delta": 0.015,
            "away_delta": -0.015,
            "summary": (
                f"主裁判：{referee_name}【严厉哨触发】场均黄牌 {prof['avg_yellow']} 张"
                f"（联赛均值 {prof['league_avg_yellow']}），场均红牌 {prof['avg_red']} 张，"
                f"红点风险偏高，客队激进防守易吃亏"
            ),
        }
    if idx <= 0.80:
        return {
            "triggered": True,
            "referee": referee_name,
            "profile": prof,
            "home_delta": 0.01,
            "away_delta": 0.01,
            "summary": (
                f"主裁判：{referee_name}【宽松哨触发】场均黄牌仅 {prof['avg_yellow']} 张，"
                f"比赛流畅度高、对抗容忍度大，利于双方快节奏进攻"
            ),
        }

    return {
        "triggered": False,
        "referee": referee_name,
        "profile": prof,
        "home_delta": 0.0,
        "away_delta": 0.0,
        "summary": (
            f"主裁判：{referee_name}（正常尺度：场均黄牌 {prof['avg_yellow']} 张，不触发额外修正）"
        ),
    }


def analyze_odds_trend(odds_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析本地定时抓拍的盘口走势（初盘 vs 最新即时盘）"""
    if not odds_history:
        return {
            "market_prob_home": None,
            "market_prob_draw": None,
            "market_prob_away": None,
            "trend_note": "暂无公开赔率快照（等待下次自动抓拍）",
            "abnormal_shift": False,
            "dh": 0.0,
            "da": 0.0,
        }

    first = odds_history[0]
    latest = odds_history[-1]
    mh = latest.get("home_implied")
    md = latest.get("draw_implied")
    ma = latest.get("away_implied")

    if len(odds_history) == 1:
        note = (
            f"当前初盘参考（{latest['source']}）：主胜 {latest['home_odds']} / 平 {latest['draw_odds']} / 客胜 {latest['away_odds']}"
            + (f" | 盘口 {latest['asian_handicap']}" if latest.get("asian_handicap") else "")
            + "（已记录首帧快照，持续跟踪后续临场变化）"
        )
        return {
            "market_prob_home": mh,
            "market_prob_draw": md,
            "market_prob_away": ma,
            "trend_note": note,
            "abnormal_shift": False,
            "dh": 0.0,
            "da": 0.0,
        }

    dh = round((mh - first["home_implied"]) * 100, 1)
    da = round((ma - first["away_implied"]) * 100, 1)
    abnormal = abs(dh) >= 5.0 or abs(da) >= 5.0

    shift_parts = []
    if abs(dh) >= 2.0:
        shift_parts.append(f"主胜隐含概率{'上升' if dh > 0 else '下降'} {abs(dh):.1f}%")
    if abs(da) >= 2.0:
        shift_parts.append(f"客胜隐含概率{'上升' if da > 0 else '下降'} {abs(da):.1f}%")

    trend_core = "，".join(shift_parts) if shift_parts else "盘口走势平稳，无明显资金异动"
    prefix = "⚠️【异常变盘预警】" if abnormal else "盘口走势："
    note = (
        f"{prefix}{trend_core}（初盘 {first['home_odds']}/{first['draw_odds']}/{first['away_odds']}"
        f" → 即时 {latest['home_odds']}/{latest['draw_odds']}/{latest['away_odds']}，共 {len(odds_history)} 次快照）"
    )
    return {
        "market_prob_home": mh,
        "market_prob_draw": md,
        "market_prob_away": ma,
        "trend_note": note,
        "abnormal_shift": abnormal,
        "dh": dh,
        "da": da,
    }


def compute_traffic_light(
    final_probs: tuple[float, float, float],
    market_probs: tuple[Optional[float], Optional[float], Optional[float]],
    has_strong_intel: bool,
    abnormal_odds_shift: bool,
    odds_dh: float = 0.0,
    odds_da: float = 0.0,
    has_lineup_rotation: bool = False,
    recommended_outcome: Optional[str] = None,
    raw_probs: Optional[tuple[float, float, float]] = None,
) -> tuple[str, str]:
    """
    v3.0 第三层：市场赔率红绿灯体检（964场大样本 + 82场极端冷门轮双重校验严格单调 GREEN > YELLOW > RED）：
    核心革新：用【锚定前的裸数理模型 raw_probs】与【市场去水概率 market_probs】检验真共识，
    杜绝锚定后再拿自己跟市场对比自夸“高度一致”！
    1. 资金逆向砸盘（主推方向临场暴跌 >=5%）：立刻亮 🔴红灯
    2. 裸模型与市场方向相反且差值 >=10%（无重磅伤停支撑）：亮 🔴红灯
    3. 五五开泥潭局（最高概率 <43% 且领先第二项 <8%）：严禁亮绿灯，非平局单挑直接亮 🔴红灯避雷
    4. 临场换了 >=3 名主力轮换：绿灯自动降档为 🟡黄灯
    5. 真正 🟢绿灯：方向真共识 + 最终主推概率 >=48% + 领先第二项 >=14% + 裸差 <14%
    """
    if any(x is None for x in market_probs):
        return "YELLOW", "暂时还没抓到全球主流赔率做对比，建议临开球前再看一眼最新变化。"

    m_probs = (float(market_probs[0]), float(market_probs[1]), float(market_probs[2]))
    cmp_probs = raw_probs if raw_probs is not None else final_probs

    idx_map = {"H": 0, "D": 1, "A": 2}
    rec_idx = idx_map.get(recommended_outcome, max(range(3), key=lambda i: final_probs[i]))
    raw_idx = max(range(3), key=lambda i: cmp_probs[i])
    mkt_idx = max(range(3), key=lambda i: m_probs[i])

    # 裸模型与市场在最终主推方向的真实绝对差（以及最大差）
    raw_rec_diff = abs(cmp_probs[rec_idx] - m_probs[rec_idx])
    max_raw_diff = max(abs(r - m) for r, m in zip(cmp_probs, m_probs))
    diff_pct = round(raw_rec_diff * 100, 1)

    sorted_f = sorted(final_probs, reverse=True)
    max_p = sorted_f[0]
    p_margin = sorted_f[0] - sorted_f[1]

    raw_agrees_market = (raw_idx == mkt_idx)
    final_agrees_market = (rec_idx == mkt_idx)
    market_more_bullish = final_agrees_market and (m_probs[rec_idx] >= cmp_probs[rec_idx])

    # 1. 临场资金逆向砸盘（>=5%）
    reverse_shift = (rec_idx == 0 and odds_dh <= -5.0) or (rec_idx == 2 and odds_da <= -5.0)
    if reverse_shift:
        drop = abs(odds_dh if rec_idx == 0 else odds_da)
        return "RED", f"⚠️ 临场资金逆向砸盘！我方主推方向隐含胜率从初盘暴跌 {drop:.1f}%，极可能有突发伤停或轮换，直接跳过。"

    if abnormal_odds_shift and not market_more_bullish and max_raw_diff > 0.10:
        return "RED", f"临场赔率突然大变，且裸模型与市场相差 {round(max_raw_diff*100,1)}%，可能存在内幕或突发伤停，跳过观望。"

    # 2. 高赔平局单挑专用体检（单推 D 绝不进绿灯重注池，最高给黄灯轻注参考）
    if rec_idx == 1:
        mkt_tight = abs(m_probs[0] - m_probs[2]) <= 0.14 and m_probs[1] >= 0.26
        if mkt_tight and not has_lineup_rotation:
            return "YELLOW", f"模型与市场均指向低球胶着局（平局概率 {final_probs[1]*100:.0f}%），可轻注单挑平局，禁进稳胆串。"
        return "RED", f"平局格局信号不够一致或存在临场变数（偏差 {diff_pct}%），建议观望跳过。"

    # 3. 裸模型与市场方向打架（核心避雷闸门：964场验证 RED 命中仅37.2% / ROI -11.9%）
    if not raw_agrees_market:
        if raw_rec_diff >= MARKET_TRAFFIC_LIGHT["red_conflict_diff"] and not has_strong_intel:
            return "RED", f"⚠️ 裸模型与全球赔率方向打架（相差 {diff_pct}%），历史该类对顶局爆冷率极高，直接观望跳过。"
        if has_strong_intel:
            return "YELLOW", f"裸模型与市场初判存在分歧（差 {diff_pct}%），但有伤停/体能情报支撑，锚定后仅作轻注参考。"
        return "YELLOW", f"⚠️ 看法分歧：裸模型与赔率偏向不同（差 {diff_pct}%），已做市场锚定校准，建议看首发再定或观望。"

    # 4. 五五开泥潭局硬拦截（964场验证 max_p<45% 亏损 -9.2%）
    if max_p < 0.43 and p_margin < 0.08:
        return "RED", f"⚠️ 典型五五开泥潭局（最高胜率仅 {max_p*100:.0f}%，领先仅 {p_margin*100:.0f}%），强买3选1极易翻车，直接观望或改看大小球/双选。"

    # 5. 真正 🟢绿灯共振（严格对标964场+82场单调校验门槛：同向 + max_p>=48% + margin>=14% + 裸差<14%）
    if (
        raw_agrees_market
        and final_agrees_market
        and max_p >= 0.48
        and p_margin >= 0.14
        and raw_rec_diff < MARKET_TRAFFIC_LIGHT["green_max_diff"]
    ):
        if has_lineup_rotation:
            return "YELLOW", f"⚠️ 临场轮换降档：虽与赔率同向共振（裸差 {diff_pct}%），但检测到球队换了3名以上主力，小心留力翻车。"
        return "GREEN", f"v3.0 裸模型与全球主流赔率同向共识（主推 {max_p*100:.0f}%，领先 {p_margin*100:.0f}%，裸差仅 {diff_pct}%），无暗雷，可作精选主看。"

    # 6. 市场更看好的同向强队（避免把极深盘豪门误杀）
    if raw_agrees_market and final_agrees_market and market_more_bullish and max_p >= 0.56 and p_margin >= 0.20:
        if has_lineup_rotation:
            return "YELLOW", f"⚠️ 临场轮换降档：豪门同向共振但临场换了3名以上主力，警惕大热留力翻车。"
        return "GREEN", f"v3.0 裸模型与赔率同向共振且市场更看好（主推 {max_p*100:.0f}%），稳胆共识强。"

    # 7. 其余焦灼球 / 轻度分歧 -> 🟡黄灯
    if max_p < 0.48 or p_margin < 0.14:
        return "YELLOW", f"双方实力较为接近（主推 {max_p*100:.0f}%，领先 {p_margin*100:.0f}%），3选1胜平负容错低，建议优先看大2.5/双选或观望。"
    return "YELLOW", f"裸模型与市场存在 {diff_pct}% 偏差，已通过 v3.0 贝叶斯锚定折中，建议等赛前首发或轻仓参考。"


def clamp_intel_items(raw_items: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], float, float]:
    """
    强制执行咱们约定的【动态情报封顶规则】：
    每项严格限制在 INTEL_LIMITS[category].max_abs 内，单队总修正不超过 ±25%。
    """
    cleaned: List[Dict[str, Any]] = []
    sum_h = 0.0
    sum_a = 0.0

    for item in raw_items:
        cat = item.get("category", "injuries_lineup")
        meta = INTEL_LIMITS.get(cat, {"label": cat, "max_abs": 0.10})
        cap = float(meta["max_abs"])

        hd = float(item.get("home_delta", 0.0))
        ad = float(item.get("away_delta", 0.0))
        hd_clamped = round(max(-cap, min(cap, hd)), 4)
        ad_clamped = round(max(-cap, min(cap, ad)), 4)

        sum_h += hd_clamped
        sum_a += ad_clamped

        cleaned.append(
            {
                "category": cat,
                "label": meta["label"],
                "home_delta": hd_clamped,
                "away_delta": ad_clamped,
                "reason": str(item.get("reason") or "").strip(),
                "source_url": str(item.get("source_url") or "").strip(),
                "source_name": str(item.get("source_name") or "公开情报").strip(),
            }
        )

    total_h = round(max(-TOTAL_INTEL_CAP, min(TOTAL_INTEL_CAP, sum_h)), 4)
    total_a = round(max(-TOTAL_INTEL_CAP, min(TOTAL_INTEL_CAP, sum_a)), 4)
    return cleaned, total_h, total_a


def compute_confidence_score(pred: Dict[str, Any]) -> Dict[str, Any]:
    """
    v3.0 校准版综合把握度评分（0~100分）与可执行精选分层（964场大样本验证）：
    - 严禁“全量场次硬买3选1”：明确区分【可执行精选(GREEN & >=60分)】与【观望/改看2选1(大小球/双选)】
    - 与 v3.0 红绿灯严格联动，彻底消除“绿灯得分虚高但命中不如红灯”的倒挂现象
    """
    ph = float(pred.get("final_prob_home") or 0.0)
    pd_val = float(pred.get("final_prob_draw") or 0.0)
    pa = float(pred.get("final_prob_away") or 0.0)
    rec_code = pred.get("recommended_outcome") or ("H" if ph >= max(pd_val, pa) else ("A" if pa >= pd_val else "D"))
    rec_map = {"H": ph, "D": pd_val, "A": pa}
    rec_p = rec_map.get(rec_code, max(ph, pd_val, pa))

    probs = sorted([ph, pd_val, pa], reverse=True)
    top_p, second_p = probs[0], probs[1]
    margin = max(0.0, top_p - second_p)
    is_tossup = bool(top_p < 0.44 and margin < 0.09)

    mh = pred.get("market_prob_home")
    md = pred.get("market_prob_draw")
    ma = pred.get("market_prob_away")
    has_mkt = mh is not None and md is not None and ma is not None
    mkt_rec_p = None
    mkt_fav_code = None
    if has_mkt:
        mkt_map = {"H": float(mh), "D": float(md), "A": float(ma)}
        mkt_rec_p = mkt_map.get(rec_code)
        mkt_fav_code = max(mkt_map, key=mkt_map.get)

    same_dir = (mkt_fav_code == rec_code) if mkt_fav_code else True
    eff_p = min(rec_p, 0.50 * rec_p + 0.50 * mkt_rec_p) if (mkt_rec_p is not None and same_dir) else rec_p

    # v3.0 评分核心（与 964 场消融实验保持单调对齐，同时拉高 70~95 高分段区分度避免扎堆撞顶）
    light = pred.get("traffic_light") or "YELLOW"
    s_prob_main = max(0.0, (eff_p - 0.35) * 72.0)
    s_margin = max(0.0, margin * 32.0)
    s_prob = round(s_prob_main + s_margin, 1)

    if light == "GREEN":
        s_market = 10.0
    elif light == "YELLOW":
        s_market = -4.0
    else:
        s_market = -20.0

    odds_note = pred.get("odds_trend_note") or ""
    s_data = 0.0
    if has_mkt:
        s_data += 2.0
    if "异常变盘" not in odds_note and "暂无公开赔率" not in odds_note:
        s_data += 1.0
    xg_diff = abs(float(pred.get("final_home_xg") or 0.0) - float(pred.get("final_away_xg") or 0.0))
    s_xg = round(min(4.0, xg_diff * 2.0), 1)

    raw_total = 38.0 + s_prob + s_market + s_data + s_xg

    # 赔率天花板与风险压顶闸门
    cap_reason = ""
    if mkt_rec_p is not None:
        if mkt_rec_p < 0.50:
            if raw_total > 64.0:
                raw_total = 64.0
                cap_reason = "中高赔博弈局(限64分防误当稳胆)"
        elif mkt_rec_p < 0.62:
            if raw_total > 72.0:
                raw_total = 72.0
                cap_reason = "中赔防冷限高72分"

    t_note = str(pred.get("traffic_note") or "")
    if "临场轮换降档" in t_note:
        raw_total = min(raw_total, 58.0)
    if "打架" in t_note:
        raw_total = min(raw_total, 52.0)
    if light == "RED":
        raw_total = min(raw_total, 48.0)

    total = round(max(5.0, min(96.0, raw_total)), 1)

    is_reverse_crash = "逆向砸盘" in t_note
    is_draw_pick = (rec_code == "D")
    is_upset_value = False
    if is_draw_pick and not is_reverse_crash:
        is_upset_value = True
        total = min(total, 59.0)  # 高赔平局单挑严禁混进可执行稳胆池
    elif has_mkt and not is_reverse_crash and mkt_rec_p is not None:
        if (not same_dir and rec_p >= 0.36) or (mkt_rec_p <= 0.44 and rec_p >= mkt_rec_p + 0.04):
            is_upset_value = True

    # 中低赔主胜陷阱（1.45~1.75区间在964场真实历史回测 ROI -7.45%，需特别警示）
    is_mid_home_trap = bool(
        rec_code == "H" and mkt_rec_p is not None and 0.54 <= mkt_rec_p < 0.66
    )

    # v3.0 可执行精选标志 & 大小球大2.5精选标志
    is_executable = bool(light == "GREEN" and total >= V30_EXEC_MIN_SCORE and not is_reverse_crash and not is_tossup)
    over_25_prob = float(pred.get("over_25_prob") or 0.0)
    is_ou25_featured = bool(over_25_prob >= 0.58 and not is_reverse_crash)

    if total >= 78 and is_executable:
        stars, tier = "⭐⭐⭐⭐⭐", "极高把握·真深盘稳胆"
    elif total >= 70 and is_executable:
        stars, tier = "⭐⭐⭐⭐⭐", "高把握·可执行精选"
    elif is_executable:
        stars, tier = "⭐⭐⭐⭐", "较高把握·可执行精选"
    elif total >= 52 and light != "RED":
        stars, tier = "⭐⭐⭐", "中等焦灼·优先看大2.5/双选或观望"
    elif light != "RED":
        stars, tier = "⭐⭐", "把握偏低·建议观望跳过"
    else:
        stars, tier = "⭐", "高危红灯·坚决跳过"

    plain_reasons = []
    if eff_p >= 0.65:
        plain_reasons.append("深盘硬实力与全球赔率双共振")
    elif eff_p >= 0.50:
        plain_reasons.append("实力占优且与市场共识一致")
    else:
        plain_reasons.append("两队实力接近(3选1容错偏低)")

    if light == "GREEN":
        plain_reasons.append("🟢裸模型与市场同向无暗雷")
    elif light == "YELLOW":
        plain_reasons.append("🟡存在分歧或焦灼(宜看2选1/观望)")
    else:
        plain_reasons.append("🔴分歧/泥潭/异动高危(已压榜尾)")
    if cap_reason:
        plain_reasons.append(cap_reason)

    side_word = "主胜" if rec_code == "H" else ("客胜" if rec_code == "A" else "平局")
    dc_hint = "主不败(1X)" if ph >= pa else "客不败(X2)"
    dc_p = (ph + pd_val) if ph >= pa else (pa + pd_val)
    ou_hint = f" · 🔥大2.5球精选({over_25_prob*100:.0f}%)" if is_ou25_featured else ""

    if is_reverse_crash:
        play_advice = "🚫 临场逆向砸盘：资金反向暴跌极易爆冷，坚决跳过"
    elif light == "RED":
        play_advice = f"🚫 高危观望：{'五五开泥潭局' if is_tossup else '模型与赔率打架/异动'}，3选1直接跳过不碰{ou_hint}"
    elif is_draw_pick:
        play_advice = f"⚖️ 高赔平局单挑：两队低球胶着，可极轻注单挑【平局】，严禁进稳胆串"
    elif is_executable and total >= 75:
        play_advice = f"🛡️ 可执行真稳胆：【{side_word}】（深盘共振，964场历史75%命中，可作稳健2串1锚点）{ou_hint}"
    elif is_executable and is_mid_home_trap:
        play_advice = f"🎯 可执行精选(⚠️中低赔防平)：看【{side_word}】，但1.45~1.75主胜属冷门高发区，可配 {dc_hint}({dc_p*100:.0f}%) 防冷{ou_hint}"
    elif is_executable:
        play_advice = f"🎯 可执行精选：【{side_word}】（同向共振精选单，理性均注）{ou_hint}"
    elif is_ou25_featured:
        play_advice = f"🔥 3选1观望 · 改看【大2.5球精选({over_25_prob*100:.0f}%)】：胜负偏焦灼，大球概率更具优势"
    elif light == "YELLOW":
        play_advice = f"🟡 观望局（不进精选单）：胜负暂倾向【{side_word}】，如要参与优先考虑2选1【{dc_hint} {dc_p*100:.0f}%】或直接跳过"
    else:
        play_advice = "🚫 观望跳过：把握不足，宁缺毋滥"

    reason = " + ".join(plain_reasons)
    return {
        "score": total,
        "stars": stars,
        "tier": tier,
        "reason": reason,
        "play_advice": play_advice,
        "is_executable": is_executable,
        "is_ou25_featured": is_ou25_featured,
        "is_tossup": is_tossup,
        "is_upset_value": is_upset_value,
        "is_mid_home_trap": is_mid_home_trap,
        "breakdown": {
            "prob_score": s_prob,
            "market_score": s_market,
            "data_score": s_data,
            "xg_score": s_xg,
        },
    }


def predict_match(
    match: Dict[str, Any],
    ai_intel_items: Optional[List[Dict[str, Any]]] = None,
    stage: str = "PREMATCH",
    lock: bool = False,
    fetch_live_summary: bool = True,
) -> Dict[str, Any]:
    """
    执行单场完整三层预测并存入数据库。
    ai_intel_items 可由 Antigravity Skill（方案B）联网核查后传入结构化加减分明细。
    """
    ENGINE_CACHE.ensure_loaded()
    settings = load_settings()
    xg_blend = float(settings.get("xg_blend_weight", 0.35))

    league_code = match["league_code"]
    home = match["home_team"]
    away = match["away_team"]

    # 如果还没有裁判信息且允许拉详情，顺手向 ESPN 拉一次（临场还能拿官方首发）
    referee_name = match.get("referee") or ""
    live_summary: Dict[str, Any] = {}
    if fetch_live_summary and match.get("espn_event_id"):
        live_summary = fetch_event_summary(league_code, match["espn_event_id"])
        if not referee_name and live_summary.get("referee"):
            referee_name = live_summary["referee"]

    # 先提前读取赔率快照（供欧冠小联赛贝叶斯市场锚定、EV价值计算与红绿灯体检复用）
    odds_history = get_odds_history(match["match_id"])
    odds_analysis = analyze_odds_trend(odds_history)
    latest_odds_row = odds_history[-1] if odds_history else {}

    # ========== 第 1 层：纯数理底盘（Dixon-Coles+主客拆分+xG / 全欧ELO） ==========
    lam_h, lam_a, rho = None, None, -0.06
    dc_model = ENGINE_CACHE.league_models.get(league_code)
    in_top5_dc = False
    if dc_model and dc_model.is_fitted:
        eg = dc_model.predict_expected_goals(home, away)
        if eg:
            lam_h, lam_a = eg
            rho = dc_model.rho
            in_top5_dc = True

    has_h_elo = home in ENGINE_CACHE.elo_map
    has_a_elo = away in ENGINE_CACHE.elo_map
    home_elo = ENGINE_CACHE.elo_map.get(home, 1460.0)
    away_elo = ENGINE_CACHE.elo_map.get(away, 1460.0)

    if lam_h is None or lam_a is None:
        lam_h, lam_a = elo_to_expected_goals(home_elo, away_elo)

    # 融合预期进球（Understat xG / 射门拟合 xG），戳穿“纯靠运气连胜”假象
    h_xg_info = ENGINE_CACHE.get_team_xg(league_code, home)
    a_xg_info = ENGINE_CACHE.get_team_xg(league_code, away)
    if h_xg_info and a_xg_info:
        xg_lam_h = 0.5 * (h_xg_info["home_xg_for"] + a_xg_info["away_xg_against"])
        xg_lam_a = 0.5 * (a_xg_info["away_xg_for"] + h_xg_info["home_xg_against"])
        xg_lam_h = 0.65 * xg_lam_h + 0.35 * (0.5 * (h_xg_info["recent6_xg_for"] + a_xg_info["recent6_xg_against"]))
        xg_lam_a = 0.65 * xg_lam_a + 0.35 * (0.5 * (a_xg_info["recent6_xg_for"] + h_xg_info["recent6_xg_against"]))

        lam_h = round((1.0 - xg_blend) * lam_h + xg_blend * xg_lam_h, 3)
        lam_a = round((1.0 - xg_blend) * lam_a + xg_blend * xg_lam_a, 3)

    # 锚定前的纯数理底盘（存入 base_* 永久保留，并用于 v3.0 红绿灯检验真共识）
    base_matrix = build_score_matrix(lam_h, lam_a, rho=rho)

    # ========== 第 2 层：动态情报修正（自动触发器 + 纯文本防冲突人工/AI情报账单） ==========
    with get_conn() as conn:
        recent_db = [dict(r) for r in conn.execute("SELECT home_team, away_team, kickoff_utc, status FROM matches WHERE status='FINISHED'").fetchall()]
    fatigue_info = compute_rest_and_fatigue(
        home, away, match["kickoff_utc"], ENGINE_CACHE.euro_df if ENGINE_CACHE.euro_df is not None else ENGINE_CACHE.all_df, recent_db
    )

    weather_info = fetch_match_weather(home, away, league_code, match["kickoff_utc"])
    referee_info = evaluate_referee_trigger(referee_name, ENGINE_CACHE.ref_profiles)

    # 若外部未显式传 ai_intel_items，自动加载纯文本防冲突账单 manual_intel.json
    effective_manual = ai_intel_items if ai_intel_items is not None else load_manual_intel(match["match_id"])
    combined_items: List[Dict[str, Any]] = list(effective_manual or [])
    existing_cats = {x.get("category") for x in combined_items}

    # v1.9 自动检测临场官宣首发是否发生 3+ 主力轮换（0成本对比连续两场首发名单）
    has_lineup_rotation = False
    if "injuries_lineup" not in existing_cats and live_summary.get("starters"):
        rot_item = detect_lineup_rotation(
            home, away, match["home_team_cn"], match["away_team_cn"], live_summary["starters"]
        )
        if rot_item:
            combined_items.append(rot_item)
            existing_cats.add("injuries_lineup")
            has_lineup_rotation = True
    elif live_summary.get("starters"):
        # 即使已有手工伤停记录，也顺手检测临场轮换用于红绿灯降档提醒
        rot_check = detect_lineup_rotation(
            home, away, match["home_team_cn"], match["away_team_cn"], live_summary["starters"]
        )
        if rot_check:
            has_lineup_rotation = True

    if "fixture_fatigue" not in existing_cats and (
        fatigue_info["auto_home_delta"] != 0.0 or fatigue_info["auto_away_delta"] != 0.0
    ):
        combined_items.append(
            {
                "category": "fixture_fatigue",
                "home_delta": fatigue_info["auto_home_delta"],
                "away_delta": fatigue_info["auto_away_delta"],
                "reason": fatigue_info["summary"],
                "source_name": "自动赛程体能计算器",
                "source_url": "",
            }
        )

    if "weather_referee" not in existing_cats and (
        weather_info.get("triggered") or referee_info.get("triggered")
    ):
        wr_h = float(weather_info.get("home_delta", 0.0)) + float(referee_info.get("home_delta", 0.0))
        wr_a = float(weather_info.get("away_delta", 0.0)) + float(referee_info.get("away_delta", 0.0))
        # v3.0 约束：若市场已明确开出 >=3.25 大球盘，不对低温做机械双向扣分（解决德甲冬季大球局误扣问题）
        ou_line_val = latest_odds_row.get("over_under_line")
        if (
            ou_line_val is not None
            and float(ou_line_val) >= 3.25
            and weather_info.get("triggered")
            and "低温" in str(weather_info.get("summary") or "")
            and not referee_info.get("triggered")
        ):
            wr_h, wr_a = 0.0, 0.0
        parts = []
        if weather_info.get("triggered") and (wr_h != 0.0 or wr_a != 0.0):
            parts.append(weather_info["summary"])
        if referee_info.get("triggered"):
            parts.append(referee_info["summary"])
        if parts:
            combined_items.append(
                {
                    "category": "weather_referee",
                    "home_delta": wr_h,
                    "away_delta": wr_a,
                    "reason": "；".join(parts),
                    "source_name": "Open-Meteo气象 + 历史裁判档案",
                    "source_url": "",
                }
            )

    cleaned_items, total_h_delta, total_a_delta = clamp_intel_items(combined_items)

    # 先应用第 2 层动态情报得到「情报修正后数理 λ」（锚定前）
    intel_lam_h = round(max(0.20, lam_h * (1.0 + total_h_delta)), 3)
    intel_lam_a = round(max(0.20, lam_a * (1.0 + total_a_delta)), 3)
    raw_intel_matrix = build_score_matrix(intel_lam_h, intel_lam_a, rho=rho)

    # ========== v3.0 核心升级：全覆盖市场无水预期进球贝叶斯锚定（对数/几何域池化） ==========
    anchor_weight = 0.0
    mkt_eg = None
    if odds_analysis["market_prob_home"] is not None:
        mkt_eg = invert_market_to_expected_goals(
            (
                odds_analysis["market_prob_home"],
                odds_analysis["market_prob_draw"],
                odds_analysis["market_prob_away"],
            ),
            over_under_line=latest_odds_row.get("over_under_line"),
            over_odds=latest_odds_row.get("over_odds"),
            under_odds=latest_odds_row.get("under_odds"),
        )
        if mkt_eg:
            if league_code == "UCL":
                # 欧冠跨联赛（任一队不在五大联赛 DC/xG 内）强锚定 0.85，五大内战 0.78
                both_top5 = (home in ENGINE_CACHE.proxy_xg) and (away in ENGINE_CACHE.proxy_xg)
                anchor_weight = V30_ANCHOR_WEIGHT_UCL_TOP5 if both_top5 else V30_ANCHOR_WEIGHT_UCL_CROSS
            elif in_top5_dc:
                anchor_weight = V30_ANCHOR_WEIGHT_TOP5
            else:
                anchor_weight = V30_ANCHOR_WEIGHT_UCL_CROSS

            final_lam_h = round(max(0.20, (intel_lam_h ** (1.0 - anchor_weight)) * (mkt_eg[0] ** anchor_weight)), 3)
            final_lam_a = round(max(0.20, (intel_lam_a ** (1.0 - anchor_weight)) * (mkt_eg[1] ** anchor_weight)), 3)
        else:
            final_lam_h, final_lam_a = intel_lam_h, intel_lam_a
    else:
        final_lam_h, final_lam_a = intel_lam_h, intel_lam_a

    # 若初盘->即时盘出现 >=5% 单边大幅倾斜，取消强制平局覆盖（解决 V2.6 清单 #3）
    strong_one_side_shift = abs(float(odds_analysis.get("dh") or 0.0)) >= 5.0 or abs(
        float(odds_analysis.get("da") or 0.0)
    ) >= 5.0
    final_matrix = build_score_matrix(
        final_lam_h,
        final_lam_a,
        rho=rho,
        allow_draw_override=not strong_one_side_shift,
    )

    # 附加 v3.0 锚定与大小球市场对比元数据，供详情页透明展示
    ou_o_val = latest_odds_row.get("over_odds")
    ou_u_val = latest_odds_row.get("under_odds")
    if isinstance(final_matrix.get("lottery_markets"), dict):
        ou_pick = final_matrix["lottery_markets"].get("ou25_pick") or {}
        if ou_o_val and float(ou_o_val) > 1.01:
            ou_pick["over_odds"] = round(float(ou_o_val), 2)
            ou_pick["is_featured_over"] = bool(final_matrix["over_25_prob"] >= 0.58 and float(ou_o_val) >= 1.65)
        if ou_u_val and float(ou_u_val) > 1.01:
            ou_pick["under_odds"] = round(float(ou_u_val), 2)
        final_matrix["lottery_markets"]["ou25_pick"] = ou_pick
        final_matrix["lottery_markets"]["v30_meta"] = {
            "anchor_weight": anchor_weight,
            "raw_prob_home": raw_intel_matrix["prob_home"],
            "raw_prob_draw": raw_intel_matrix["prob_draw"],
            "raw_prob_away": raw_intel_matrix["prob_away"],
            "raw_home_xg": intel_lam_h,
            "raw_away_xg": intel_lam_a,
            "mkt_home_xg": mkt_eg[0] if mkt_eg else None,
            "mkt_away_xg": mkt_eg[1] if mkt_eg else None,
            "draw_override_triggered": bool(final_matrix.get("draw_override_triggered")),
            "is_tossup": bool(final_matrix.get("is_tossup")),
        }

    # ========== 第 3 层：盘口走势 + v3.0 裸模型真共识红绿灯体检 + EV价值评估 + 综合把握度 ==========
    has_strong_intel = abs(total_h_delta) >= 0.05 or abs(total_a_delta) >= 0.05

    traffic_light, traffic_note = compute_traffic_light(
        (final_matrix["prob_home"], final_matrix["prob_draw"], final_matrix["prob_away"]),
        (
            odds_analysis["market_prob_home"],
            odds_analysis["market_prob_draw"],
            odds_analysis["market_prob_away"],
        ),
        has_strong_intel=has_strong_intel,
        abnormal_odds_shift=odds_analysis["abnormal_shift"],
        odds_dh=odds_analysis.get("dh", 0.0),
        odds_da=odds_analysis.get("da", 0.0),
        has_lineup_rotation=has_lineup_rotation,
        recommended_outcome=final_matrix["recommended_outcome"],
        raw_probs=(raw_intel_matrix["prob_home"], raw_intel_matrix["prob_draw"], raw_intel_matrix["prob_away"]),
    )
    if anchor_weight > 0:
        traffic_note = f"（v3.0 市场锚定 {int(round(anchor_weight*100))}%）{traffic_note}"

    value_ev = compute_ev_and_kelly(
        (final_matrix["prob_home"], final_matrix["prob_draw"], final_matrix["prob_away"]),
        (
            latest_odds_row.get("home_odds"),
            latest_odds_row.get("draw_odds"),
            latest_odds_row.get("away_odds"),
        ),
    )

    news_injuries = {
        "injuries": live_summary.get("injuries") or [],
        "news_headlines": live_summary.get("news_headlines") or [],
        "last_five": {
            "home": (live_summary.get("last_five") or {}).get(home, ""),
            "away": (live_summary.get("last_five") or {}).get(away, ""),
        },
        "starters": live_summary.get("starters") or {},
    }

    outcome_zh = {"H": f"主胜（{match['home_team_cn']}）", "D": "平局", "A": f"客胜（{match['away_team_cn']}）"}[
        final_matrix["recommended_outcome"]
    ]
    top3_str = " / ".join(f"{x['score']}({x['prob']*100:.1f}%)" for x in final_matrix["top3_scores"])
    summary_text = (
        f"主推方向：{outcome_zh} | 胜平负概率 {final_matrix['prob_home']*100:.1f}% / "
        f"{final_matrix['prob_draw']*100:.1f}% / {final_matrix['prob_away']*100:.1f}% | "
        f"Top3比分：{top3_str} | 预期进球 {final_lam_h:.2f} : {final_lam_a:.2f}"
    )

    pred_record: Dict[str, Any] = {
        "match_id": match["match_id"],
        "stage": stage,
        "is_locked": 1 if lock else 0,
        "model_version": settings.get("model_version", MODEL_VERSION_LABEL),
        "created_at": now_iso(),
        "base_home_xg": lam_h,
        "base_away_xg": lam_a,
        "base_prob_home": base_matrix["prob_home"],
        "base_prob_draw": base_matrix["prob_draw"],
        "base_prob_away": base_matrix["prob_away"],
        "intel_items_json": json.dumps(cleaned_items, ensure_ascii=False),
        "home_intel_delta": total_h_delta,
        "away_intel_delta": total_a_delta,
        "weather_json": json.dumps(weather_info, ensure_ascii=False),
        "referee_json": json.dumps(referee_info, ensure_ascii=False),
        "fatigue_json": json.dumps(fatigue_info, ensure_ascii=False),
        "final_home_xg": final_lam_h,
        "final_away_xg": final_lam_a,
        "final_prob_home": final_matrix["prob_home"],
        "final_prob_draw": final_matrix["prob_draw"],
        "final_prob_away": final_matrix["prob_away"],
        "recommended_outcome": final_matrix["recommended_outcome"],
        "top3_scores_json": json.dumps(final_matrix["top3_scores"], ensure_ascii=False),
        "over_25_prob": final_matrix["over_25_prob"],
        "btts_prob": final_matrix["btts_prob"],
        "market_prob_home": odds_analysis["market_prob_home"],
        "market_prob_draw": odds_analysis["market_prob_draw"],
        "market_prob_away": odds_analysis["market_prob_away"],
        "traffic_light": traffic_light,
        "traffic_note": traffic_note,
        "odds_trend_note": odds_analysis["trend_note"],
        "summary_text": summary_text,
        "media_article": "",
        "pushed_feishu": 0,
        "lottery_json": json.dumps(final_matrix.get("lottery_markets") or {}, ensure_ascii=False),
        "value_ev_json": json.dumps(value_ev, ensure_ascii=False),
        "news_injuries_json": json.dumps(news_injuries, ensure_ascii=False),
    }

    conf = compute_confidence_score(pred_record)
    pred_record["confidence_score"] = conf["score"]
    pred_record["confidence_tier"] = conf["tier"]

    # 自动生成自媒体初稿
    pred_record["media_article"] = generate_media_article(
        match=match,
        pred=pred_record,
        home_elo=home_elo,
        away_elo=away_elo,
        starters=live_summary.get("starters") or {},
    )

    pred_id = save_prediction(pred_record)
    pred_record["id"] = pred_id
    pred_record["home_elo"] = home_elo
    pred_record["away_elo"] = away_elo
    pred_record["starters"] = live_summary.get("starters") or {}
    return pred_record
