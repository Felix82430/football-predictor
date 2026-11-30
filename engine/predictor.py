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
    TOTAL_INTEL_CAP,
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

        # 五大联赛用于 Dixon-Coles 模型与裁判档案；叠加 6 大欧洲二线联赛（荷甲/葡超/比甲/土超/苏超/希超）用于全欧 ELO
        self.all_df = load_all_top5_history(force_refresh=force_refresh, include_euro_secondary=False)
        self.euro_df = load_all_top5_history(force_refresh=force_refresh, include_euro_secondary=True)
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
) -> tuple[str, str]:
    """
    第三层：市场赔率红绿灯防偏体检（v2.5 兼容高赔平局单挑规则）：
    1. 资金逆向砸盘（我方主推胜率从初盘暴跌>=5%）：立刻亮 🔴红灯
    2. 明确单推平局(D)且市场同样呈现低球胶着格局(|主-客|<=16%且平局>=25%)：不再误判成看法打架
    3. 方向相反（主胜 vs 客胜互顶）：绝不给绿灯！差值>12%亮 🔴红灯，否则降为 🟡黄灯
    4. 临场换了 >=3 名主力轮换：绿灯自动降档为 🟡黄灯
    """
    if any(x is None for x in market_probs):
        return "YELLOW", "暂时还没抓到全球主流赔率做对比，建议临开球前再看一眼最新变化。"

    m_probs = (float(market_probs[0]), float(market_probs[1]), float(market_probs[2]))
    diffs = [abs(f - m) for f, m in zip(final_probs, m_probs)]
    max_diff = max(diffs)
    diff_pct = round(max_diff * 100, 1)

    idx_map = {"H": 0, "D": 1, "A": 2}
    rec_idx = idx_map.get(recommended_outcome, max(range(3), key=lambda i: final_probs[i]))
    mkt_idx = max(range(3), key=lambda i: m_probs[i])
    same_direction = rec_idx == mkt_idx
    market_more_bullish = same_direction and (m_probs[rec_idx] >= final_probs[rec_idx])

    # 1. 判断是否出现“反向砸盘”（市场临场资金逆着我方主推方向大跌 >= 5%）
    reverse_shift = (rec_idx == 0 and odds_dh <= -5.0) or (rec_idx == 2 and odds_da <= -5.0)
    if reverse_shift:
        drop = abs(odds_dh if rec_idx == 0 else odds_da)
        return "RED", f"⚠️ 临场资金逆向砸盘！我方主推方向隐含胜率从初盘暴跌 {drop:.1f}%，极可能有突发伤停或轮换，务必看首发别重注。"

    if abnormal_odds_shift and not market_more_bullish and max_diff > MARKET_TRAFFIC_LIGHT["green_max_diff"]:
        return "RED", f"临场赔率突然大变，且和模型看法相差 {diff_pct}%！可能有突发伤病或大资金异动，一定要等赛前1小时看首发，别盲目重注。"

    # 1.5 v2.5 高赔平局单挑专用体检：市场同样焦灼(|主-客|<=16%且平局>=25%)视为合理胶着局，不误判为看法打架
    if rec_idx == 1:
        mkt_tight = abs(m_probs[0] - m_probs[2]) <= 0.16 and m_probs[1] >= 0.25
        if mkt_tight:
            if has_lineup_rotation:
                return "YELLOW", f"⚠️ 胶着局有临场轮换，平局单挑风险上升，建议观望或极轻注。"
            if max_diff <= MARKET_TRAFFIC_LIGHT["green_max_diff"]:
                return "GREEN", f"模型与全球赔率均指向势均力敌的低球胶着局（偏差仅 {diff_pct}%），具备高赔平局单挑价值。"
            return "YELLOW", f"模型看好低球胶着出平局，与市场略差 {diff_pct}%，适合单挑轻注博高赔。"
        return "YELLOW", f"模型倾向出平局，但市场更偏向单边（相差 {diff_pct}%），仅作高赔搏冷轻注参考。"

    # 2. v1.9 反向对顶警示：模型和全球主流赔率主推方向正好相反时，绝不给绿灯硬顶市场！
    if not same_direction:
        if max_diff > 0.12 and not has_strong_intel:
            return "RED", f"⚠️ 看法严重打架！模型和全球赔率主推方向正好相反（相差 {diff_pct}%），风险极高，建议直接观望跳过。"
        if has_strong_intel:
            return "YELLOW", f"模型和全球赔率主推方向相反（相差 {diff_pct}%），但查到了伤停/赛程理由支撑，可轻注搏冷单挑。"
        return "YELLOW", f"⚠️ 看法打架：模型和全球赔率主推方向相反（相差 {diff_pct}%），建议等赛前1小时看首发，或轻注搏冷单挑。"

    if max_diff <= MARKET_TRAFFIC_LIGHT["green_max_diff"]:
        if has_lineup_rotation:
            return "YELLOW", f"⚠️ 临场轮换降档：虽与赔率方向一致（差 {diff_pct}%），但检测到球队换了3名以上主力，小心强队留力或残阵翻车，建议观望跳过。"
        return "GREEN", f"数据模型和全球主流赔率看法高度一致（相差仅 {diff_pct}%），没有明显暗雷，参考价值高。"

    # 3. 主推方向完全一致且市场比模型更看好（豪门偏热场景），不再误杀成红灯
    if market_more_bullish:
        if has_lineup_rotation:
            return "YELLOW", f"⚠️ 临场轮换降档：虽同向共振，但检测到临场换了3名以上主力，警惕强队留力翻车。"
        if max_diff <= 0.16:
            return "GREEN", f"模型与主流赔率方向完全一致（市场更热，相差 {diff_pct}%），稳胆方向共识强，可留意胜平负或让球。"
        return "YELLOW", f"模型与市场方向一致，但市场过热比模型高出 {diff_pct}%，警惕强队大热倒灶，建议留意让球或观望。"

    if max_diff <= MARKET_TRAFFIC_LIGHT["yellow_max_diff"]:
        if has_strong_intel:
            return "YELLOW", f"模型和赔率有 {diff_pct}% 的分歧，但查到了伤停/赛程理由支撑，留意高赔搏冷单挑机会。"
        return "YELLOW", f"模型和赔率有 {diff_pct}% 的分歧，暂时没查到重磅伤停解释，建议等赛前1小时看首发或直接观望。"

    return "RED", f"模型和全球赔率分歧太大（相差 {diff_pct}%）！可能存在没公开的伤病或放水战意，极易爆冷，建议看热闹别重注。"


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
    v2.2 挤水分校准版综合把握度评分（0~100分）与策略分层：
    核心改进（基于 63 场实盘复盘，彻底杜绝赔率 1.60~2.15 焦灼球虚标成 85~97 分假稳胆）：
    1. 真实共识胜率（最高50分）：与市场去水隐含概率保守取低，绝不靠模型单边自嗨虚高
    2. 领先次优概率差（最高15分）：主推方向领先次优方向越远越稳
    3. 市场红绿灯共识（-15 ~ +22分）：绿灯共振加分，红灯强行降权
    4. 数据完整与净胜球（最高13分）：赔率完整平稳 + 预期进球净优势
    5. 赔率天花板硬闸门：市场隐含胜率 <63%（约赔率>1.52）封顶 73 分严禁混进稳胆池；
       市场隐含胜率 <52%（约赔率>1.85）封顶 66 分；同时独立标注「⚡ 搏冷/高赔单挑候选」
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

    # 读取市场去水隐含概率（用于真实共识胜率锚定与天花板硬控）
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
    # 保守共识胜率：避免模型过度乐观虚标高分
    if mkt_rec_p is not None and same_dir:
        eff_p = min(rec_p, 0.50 * rec_p + 0.50 * mkt_rec_p)
    else:
        eff_p = rec_p

    # 1. 真实共识胜率分（0~50分）
    s_prob_main = min(50.0, max(0.0, (eff_p - 0.34) / 0.42 * 50.0))
    # 2. 领先次优差距分（0~15分）
    s_margin = min(15.0, max(0.0, margin / 0.45 * 15.0))
    s_prob = round(s_prob_main + s_margin, 1)

    # 3. 市场红绿灯共识（-15 ~ +22分）
    light = pred.get("traffic_light") or "YELLOW"
    has_intel = abs(float(pred.get("home_intel_delta") or 0.0)) >= 0.03 or abs(
        float(pred.get("away_intel_delta") or 0.0)
    ) >= 0.03
    if light == "GREEN":
        s_market = 22.0
    elif light == "YELLOW":
        s_market = 13.0 if has_intel else 10.0
    else:
        s_market = -15.0

    # 4. 数据完整度（0~8分）与预期进球净优势（0~5分）
    s_data = 0.0
    if has_mkt:
        s_data += 4.0
    odds_note = pred.get("odds_trend_note") or ""
    if "异常变盘" not in odds_note and "暂无公开赔率" not in odds_note:
        s_data += 2.0
    if has_intel or pred.get("stage") == "FINAL":
        s_data += 2.0

    xg_diff = abs(float(pred.get("final_home_xg") or 0.0) - float(pred.get("final_away_xg") or 0.0))
    s_xg = round(min(5.0, xg_diff / 1.5 * 5.0), 1)

    raw_total = s_prob + s_market + s_data + s_xg

    # 5. v2.2 赔率天花板硬闸门（防止赔率 1.55~2.20 焦灼球混进稳胆池！）
    cap_reason = ""
    if mkt_rec_p is not None:
        if mkt_rec_p < 0.52:
            # 市场隐含胜率 <52%（约欧赔 >1.85），无论模型多看好，上限封顶 66 分
            if raw_total > 66.0:
                raw_total = 66.0
                cap_reason = "中高赔博弈局(限66分防误当稳胆)"
        elif mkt_rec_p < 0.63:
            # 市场隐含胜率 52%~63%（约欧赔 1.52~1.85），上限封顶 73 分严禁进75+稳胆池
            if raw_total > 73.0:
                raw_total = 73.0
                cap_reason = "浅中盘防冷限高73分"

    # 临场检测到 3+ 主力轮换或看法打架时额外压顶
    t_note = str(pred.get("traffic_note") or "")
    if "临场轮换降档" in t_note:
        raw_total = min(raw_total, 65.0)
    if "看法" in t_note and "打架" in t_note:
        raw_total = min(raw_total, 58.0)

    total = round(max(5.0, min(99.0, raw_total)), 1)

    # 检测是否为「⚡ 搏冷/高赔单挑候选」（含 v2.5 明确单推平局 D、逆庄家、或中高赔正EV）
    is_reverse_crash = "逆向砸盘" in t_note
    is_draw_pick = (rec_code == "D")
    is_upset_value = False
    if is_draw_pick and not is_reverse_crash:
        is_upset_value = True
        total = min(total, 64.0)  # 高赔平局单挑绝不混进稳胆串
    elif has_mkt and not is_reverse_crash and mkt_rec_p is not None:
        if (not same_dir and rec_p >= 0.36) or (mkt_rec_p <= 0.45 and rec_p >= mkt_rec_p + 0.04):
            is_upset_value = True

    # 检测是否为「⚠️ 中低赔主胜陷阱区」（主胜 + 市场隐含胜率 53%~63%，即赔率约 1.50~1.80）
    is_mid_home_trap = bool(
        rec_code == "H" and mkt_rec_p is not None and 0.53 <= mkt_rec_p < 0.64
    )

    if total >= 80:
        stars, tier = "⭐⭐⭐⭐⭐", "极高把握·真深盘稳胆"
    elif total >= 75:
        stars, tier = "⭐⭐⭐⭐⭐", "高把握·稳胆池候选"
    elif total >= 65:
        stars, tier = "⭐⭐⭐⭐", "较高把握·稳健/防平参考"
    elif total >= 52:
        stars, tier = "⭐⭐⭐", "中等把握·理性单挑/防冷"
    elif total >= 38:
        stars, tier = "⭐⭐", "把握偏低·防冷或轻注搏冷"
    else:
        stars, tier = "⭐", "高危红灯·建议避开"

    plain_reasons = []
    if eff_p >= 0.65:
        plain_reasons.append("实力与市场共识均大幅占优")
    elif eff_p >= 0.52:
        plain_reasons.append("强弱有一定差距但仍需防平")
    else:
        plain_reasons.append("两队实力接近、高赔博弈局")

    if light == "GREEN":
        plain_reasons.append("和全球主流赔率看法一致")
    elif light == "YELLOW":
        plain_reasons.append("和赔率有分歧(留意首发/冷门)")
    else:
        plain_reasons.append("和赔率分歧过大或异动(已降排)")

    if cap_reason:
        plain_reasons.append(cap_reason)

    side_word = "主胜" if rec_code == "H" else ("客胜" if rec_code == "A" else "平局")

    if is_reverse_crash:
        play_advice = "🚫 临场逆向砸盘：资金反向异动极易爆冷，直接观望跳过"
    elif is_draw_pick:
        play_advice = "⚖️ 高赔平局单挑：两队胶着且预计总球偏低，明确单推【平局】（赔率通常3.1~3.6倍，只宜单挑轻注，禁进稳胆串）"
    elif is_upset_value:
        play_advice = f"⚡ 搏冷单挑候选：明确看【{side_word}】且回报高（只适合轻注单挑，严禁进稳胆串！）"
    elif "临场轮换降档" in t_note:
        play_advice = f"⚠️ 临场轮换提醒：检测到主力轮换3人以上，单挑【{side_word}】风险大，建议直接观望跳过"
    elif light == "GREEN" and total >= 75:
        play_advice = f"🛡️ 真稳胆方向：明确单挑【{side_word}】（深盘共识强，串关稳胆候选）"
    elif is_mid_home_trap:
        play_advice = f"⚠️ 中低赔主胜警示：市场隐含胜率约 {mkt_rec_p*100:.0f}%，属冷门高发区，虽看【主胜】但慎进重串，建议观望或小注"
    elif light == "GREEN" and total >= 65:
        play_advice = f"🔥 稳健单挑：明确看【{side_word}】（理性控制仓位）"
    elif light == "GREEN":
        play_advice = f"⚖️ 实力接近：倾向单挑【{side_word}】，但强弱差距不大，轻注为主或直接跳过"
    elif light == "YELLOW":
        play_advice = f"🟡 存在分歧：暂看【{side_word}】，建议等赛前1小时看首发再定，没把握直接跳过"
    else:
        play_advice = "🚫 高危观望：分歧过大或突然变盘，直接跳过不碰"

    reason = " + ".join(plain_reasons)
    return {
        "score": total,
        "stars": stars,
        "tier": tier,
        "reason": reason,
        "play_advice": play_advice,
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

    # ========== 第 1 层：70% 客观数理底盘 ==========
    lam_h, lam_a, rho = None, None, -0.06
    dc_model = ENGINE_CACHE.league_models.get(league_code)
    if dc_model and dc_model.is_fitted:
        eg = dc_model.predict_expected_goals(home, away)
        if eg:
            lam_h, lam_a = eg
            rho = dc_model.rho

    # 欧冠跨联赛或升班马未命中单联赛模型时，用全欧11国联赛 ELO + 市场贝叶斯锚定估算（彻底消灭默认1580克隆人Bug！）
    has_h_elo = home in ENGINE_CACHE.elo_map
    has_a_elo = away in ENGINE_CACHE.elo_map
    home_elo = ENGINE_CACHE.elo_map.get(home, 1460.0)
    away_elo = ENGINE_CACHE.elo_map.get(away, 1460.0)
    cross_league_anchored = False

    if lam_h is None or lam_a is None:
        elo_lam_h, elo_lam_a = elo_to_expected_goals(home_elo, away_elo)
        # 若有市场赔率且存在缺失 ELO 的非11国冷门球队（如奥甲/挪超/阿塞拜疆等），启用贝叶斯市场锚定融合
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
                if not has_h_elo and not has_a_elo:
                    anchor_w = 0.80  # 两队均无国内联赛数据 -> 80% 锚定市场实力基准
                elif not has_h_elo or not has_a_elo:
                    anchor_w = 0.60  # 一队缺失 -> 60% 锚定市场，40% 保留已知强队 ELO
                else:
                    anchor_w = 0.30  # 两队均有真实欧洲联赛 ELO -> 仅轻度 30% 跨联赛校准
                lam_h = round((1.0 - anchor_w) * elo_lam_h + anchor_w * mkt_eg[0], 3)
                lam_a = round((1.0 - anchor_w) * elo_lam_a + anchor_w * mkt_eg[1], 3)
                cross_league_anchored = True
            else:
                lam_h, lam_a = elo_lam_h, elo_lam_a
        else:
            lam_h, lam_a = elo_lam_h, elo_lam_a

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
        parts = []
        if weather_info.get("triggered"):
            parts.append(weather_info["summary"])
        if referee_info.get("triggered"):
            parts.append(referee_info["summary"])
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

    final_lam_h = round(max(0.20, lam_h * (1.0 + total_h_delta)), 3)
    final_lam_a = round(max(0.20, lam_a * (1.0 + total_a_delta)), 3)
    final_matrix = build_score_matrix(final_lam_h, final_lam_a, rho=rho)

    # ========== 第 3 层：盘口走势 + 红绿灯体检 + EV价值评估 + 综合把握度评分 ==========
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
    )
    if cross_league_anchored:
        traffic_note = f"（已结合跨联赛赔率校准）{traffic_note}"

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
        "model_version": settings.get("model_version", "v1.5-量化体彩版"),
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
