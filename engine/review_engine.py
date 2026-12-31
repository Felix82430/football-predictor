"""
每日赛后自动核对与复盘归因引擎（用户追加核心闭环功能）
核心原则：
1. 自动核对所有已完场、且赛前有预测记录的比赛：
   - 胜平负主推是否命中
   - Top 3 比分是否命中 / 首选比分是否精准命中
   - Brier Score 概率校准误差
   - 红/黄灯冷门预警是否帮用户避开了大坑
2. 科学区分两类错误（防止把足球偶然运气误当成模型错误去胡乱调参）：
   - VARIANCE_LUCK（偶然事件）：早早红牌、射门完全压制却爆冷不进、实际xG与比分严重背离 -> 提醒“稳住别乱改权重！”
   - MODEL_OR_INTEL_MISS（模型或情报失误）：数据与场面都一边倒且赛前情报漏判或修正方向相反 -> 自动沉淀到 tuning_lessons 经验调优库！
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from config import (
    AUDIT_END_DATE,
    AUDIT_START_DATE,
    PREV_AUDIT_START_DATE,
    V30_EXEC_MIN_SCORE,
    V31_EXEC_MIN_ODDS,
)
from data_sources.espn_client import fetch_event_summary
from database import (
    add_tuning_lesson,
    get_conn,
    get_latest_prediction,
    get_odds_history,
    list_parlay_snapshots,
    now_iso,
    save_review,
)
from engine.predictor import compute_confidence_score


def _extract_red_card_minutes(red_cards: List[str]) -> List[int]:
    """提取红牌发生分钟数，仅 <=75 分钟的红牌才真正改变了比赛人数平衡"""
    mins: List[int] = []
    for rc in red_cards:
        m = re.match(r"\s*(\d+)", str(rc))
        if m:
            mins.append(int(m.group(1)))
    return mins


def _calc_brier(ph: float, pd: float, pa: float, actual: str) -> float:
    yh = 1.0 if actual == "H" else 0.0
    yd = 1.0 if actual == "D" else 0.0
    ya = 1.0 if actual == "A" else 0.0
    return round((ph - yh) ** 2 + (pd - yd) ** 2 + (pa - ya) ** 2, 4)


def review_finished_matches(
    custom_notes: Optional[Dict[str, Dict[str, str]]] = None,
    force_recheck: bool = False,
) -> List[Dict[str, Any]]:
    """
    扫描所有状态为 FINISHED 且有预测记录、尚未复盘的新完场比赛，执行赛后核对与原因归因。
    custom_notes 可由 Antigravity Skill 传入 AI 深度复盘结论（会强制覆盖对应场次）；
    已复盘过的老比赛默认跳过，避免每次重复请求 60 次外网接口或把历史旧场次当新复盘推送。
    """
    custom_notes = custom_notes or {}
    with get_conn() as conn:
        if force_recheck:
            sql = """
                SELECT m.*
                FROM matches m
                WHERE m.status = 'FINISHED'
                  AND m.home_score IS NOT NULL
                  AND m.away_score IS NOT NULL
                  AND EXISTS (SELECT 1 FROM predictions p WHERE p.match_id = m.match_id)
                ORDER BY m.kickoff_utc DESC
            """
            params: tuple = ()
        else:
            extra_ids = list(custom_notes.keys())
            if extra_ids:
                ph = ",".join("?" for _ in extra_ids)
                sql = f"""
                    SELECT m.*
                    FROM matches m
                    WHERE m.status = 'FINISHED'
                      AND m.home_score IS NOT NULL
                      AND m.away_score IS NOT NULL
                      AND EXISTS (SELECT 1 FROM predictions p WHERE p.match_id = m.match_id)
                      AND (
                          NOT EXISTS (SELECT 1 FROM post_match_reviews r WHERE r.match_id = m.match_id)
                          OR m.match_id IN ({ph})
                      )
                    ORDER BY m.kickoff_utc DESC
                """
                params = tuple(extra_ids)
            else:
                sql = """
                    SELECT m.*
                    FROM matches m
                    WHERE m.status = 'FINISHED'
                      AND m.home_score IS NOT NULL
                      AND m.away_score IS NOT NULL
                      AND EXISTS (SELECT 1 FROM predictions p WHERE p.match_id = m.match_id)
                      AND NOT EXISTS (SELECT 1 FROM post_match_reviews r WHERE r.match_id = m.match_id)
                    ORDER BY m.kickoff_utc DESC
                """
                params = ()
        finished = [dict(r) for r in conn.execute(sql, params).fetchall()]

    reviewed_list: List[Dict[str, Any]] = []
    for m in finished:
        mid = m["match_id"]
        pred = get_latest_prediction(mid)
        if not pred:
            continue

        hg, ag = int(m["home_score"]), int(m["away_score"])
        actual_score = f"{hg}-{ag}"
        actual_out = "H" if hg > ag else ("D" if hg == ag else "A")

        top3 = json.loads(pred["top3_scores_json"] or "[]")
        top3_scores = [x["score"] for x in top3]

        outcome_hit = 1 if pred["recommended_outcome"] == actual_out else 0
        top3_hit = 1 if actual_score in top3_scores else 0
        exact_top1 = 1 if (top3_scores and actual_score == top3_scores[0]) else 0
        brier = _calc_brier(
            pred["final_prob_home"], pred["final_prob_draw"], pred["final_prob_away"], actual_out
        )

        # 红/黄灯避坑判定：若赛前给了红/黄灯警告，且市场/表面强队确实翻车（或模型没命中但红灯提前拦住了）
        upset_useful = 1 if (pred["traffic_light"] in ("RED", "YELLOW") and outcome_hit == 0) else 0

        # 拉取 ESPN 赛后技术统计与红牌事件，辅助科学归因
        summary = fetch_event_summary(m["league_code"], m.get("espn_event_id") or "")
        red_cards = summary.get("red_cards") or []
        red_note = "；".join(red_cards) if red_cards else "无红牌"
        box_stats = summary.get("box_stats") or {}

        # 尝试提取射门数对比，判断是否属于“场面完全占优却运气爆冷”
        h_shots = _extract_stat_float(box_stats.get(m["home_team"], {}), "totalShots")
        a_shots = _extract_stat_float(box_stats.get(m["away_team"], {}), "totalShots")

        # 判断赛前动态情报修正是否真参与了翻转（修复 V2.6 清单 #4 误报 Bug：必须实际存在非零情报 delta）
        base_probs = {"H": pred["base_prob_home"], "D": pred["base_prob_draw"], "A": pred["base_prob_away"]}
        base_rec = max(base_probs, key=base_probs.get)
        has_nonzero_intel = (
            abs(float(pred.get("home_intel_delta") or 0.0)) + abs(float(pred.get("away_intel_delta") or 0.0))
        ) > 1e-4
        rec_changed = base_rec != pred["recommended_outcome"]
        intel_flipped = rec_changed and has_nonzero_intel
        draw_rule_flipped = rec_changed and (not has_nonzero_intel) and (pred["recommended_outcome"] == "D")
        anchor_flipped = rec_changed and (not has_nonzero_intel) and (not draw_rule_flipped)

        # 自动归因逻辑
        if outcome_hit == 1:
            attribution = "ACCURATE"
            cause = (
                f"【命中】主推方向正确（实果 {actual_score}）"
                + (f"，且命中 Top 3 比分（{' / '.join(top3_scores)}）！" if top3_hit else f"，比分略偏离 Top 3（{' / '.join(top3_scores)}）。")
            )
            if intel_flipped:
                cause += " 赛前动态情报修正成功扭转方向，证明该情报维度有效！"
            tuning = "保持当前参数与权重，将该场成功逻辑保留为正向样本。"
        else:
            # 未命中时区分“足球偶然事件”还是“模型/情报失误”
            luck_reasons = []
            early_reds = [rc for rc in red_cards if not _extract_red_card_minutes([rc]) or _extract_red_card_minutes([rc])[0] <= 75]
            if early_reds:
                luck_reasons.append(f"比赛前75分钟出现红牌改变了人数平衡（{'；'.join(early_reds)}）")
            if h_shots is not None and a_shots is not None:
                if pred["recommended_outcome"] == "H" and h_shots >= a_shots + 8:
                    luck_reasons.append(f"主队场面大幅占优（射门 {int(h_shots)}:{int(a_shots)}）却未能兑现进球")
                elif pred["recommended_outcome"] == "A" and a_shots >= h_shots + 8:
                    luck_reasons.append(f"客队场面大幅占优（射门 {int(a_shots)}:{int(h_shots)}）却未能兑现进球")

            if luck_reasons:
                attribution = "VARIANCE_LUCK"
                cause = (
                    f"【偶然运气偏差】主推 {pred['recommended_outcome']} 未中（实果 {actual_score}），但核心诱因是："
                    + "；".join(luck_reasons)
                    + "。属于足球低比分高方差的正常波动。"
                )
                tuning = "切勿因单场红牌或门柱运气盲目修改模型权重！"
            else:
                attribution = "MODEL_OR_INTEL_MISS"
                parts = [f"【模型/情报误判】主推 {pred['recommended_outcome']} 未中（实果 {actual_score}）。"]
                if intel_flipped and base_rec == actual_out:
                    parts.append("原数理底座其实预测对了，但动态情报修正力度过大导致改错方向！")
                    tuning = "复查该场动态情报加减分，考虑收紧对应维度（如战意/伤停）的修正幅度。"
                    add_tuning_lesson(
                        category="动态情报修正",
                        lesson=f"{m['home_team_cn']} vs {m['away_team_cn']}（{actual_score}）：情报修正把原本正确的数理底座改偏。",
                        suggested_action="检查该场情报来源可信度，避免在缺乏官宣首发时给出接近上限的修正分。",
                    )
                elif draw_rule_flipped:
                    parts.append("本场由低球胶着平局单挑规则触发推平未中，非动态情报误改。")
                    tuning = "持续观察平局单挑触发条件（总球期望与单边盘口倾斜门槛），切勿单场乱调。"
                elif anchor_flipped and base_rec == actual_out:
                    parts.append("裸模型方向正确但市场赔率强烈反向锚定后改判未中，属冷门逆市穿盘局。")
                    tuning = "记录市场热门爆冷样本，核对红绿灯是否已提前降档预警。"
                elif pred["traffic_light"] == "RED":
                    parts.append("赛前红绿灯已发出🔴红灯警告（与市场分歧过大），印证市场提前消化了咱未捕捉到的隐性信息。")
                    tuning = "严格遵守红灯场次纪律：凡红灯且无硬首发实锤的场次，只观望不强推。"
                else:
                    parts.append(
                        f"赛前预期进球 {pred['final_home_xg']:.2f}:{pred['final_away_xg']:.2f}，"
                        f"实际比分 {actual_score}，建议复核双方临场首发轮换、战术克制或战意是否被低估。"
                    )
                    tuning = "如连续3场同类型联赛出现主客场进球偏差，微调 Dixon-Coles 时间衰减 xi 或 xG 融合权重。"
                    add_tuning_lesson(
                        category=f"{m['league_name']}模型校准",
                        lesson=f"{m['home_team_cn']} vs {m['away_team_cn']} 预测 {pred['recommended_outcome']} 失误（实果 {actual_score}）。",
                        suggested_action="结合本周累计复盘样本，核对是否低估了多线体能衰减或替补轮换影响。",
                    )
                cause = " ".join(parts)

        # 如果 AI Skill 提供了更深度的手工/联网复盘分析，优先采用
        if mid in custom_notes:
            cn = custom_notes[mid]
            if cn.get("attribution_type"):
                attribution = cn["attribution_type"]
            if cn.get("root_cause_analysis"):
                cause = cn["root_cause_analysis"]
            if cn.get("tuning_suggestion"):
                tuning = cn["tuning_suggestion"]

        # 计算收盘赔率价值 CLV（最终封盘隐含概率 - 早期快照隐含概率，正值说明我们提前抓住了大资金方向）
        clv_diff = None
        odds_hist = get_odds_history(mid)
        if len(odds_hist) >= 2:
            key_map = {"H": "home_implied", "D": "draw_implied", "A": "away_implied"}
            imp_key = key_map.get(pred["recommended_outcome"], "home_implied")
            p_open = odds_hist[0].get(imp_key)
            p_close = odds_hist[-1].get(imp_key)
            if p_open is not None and p_close is not None:
                clv_diff = round((p_close - p_open) * 100.0, 2)

        conf_score = pred.get("confidence_score")
        if conf_score is None:
            conf_score = compute_confidence_score(pred)["score"]

        review_record = {
            "match_id": mid,
            "prediction_id": pred["id"],
            "reviewed_at": now_iso(),
            "actual_home_score": hg,
            "actual_away_score": ag,
            "actual_outcome": actual_out,
            "outcome_hit": outcome_hit,
            "top3_score_hit": top3_hit,
            "exact_top1_hit": exact_top1,
            "brier_score": brier,
            "upset_alert_useful": upset_useful,
            "attribution_type": attribution,
            "actual_xg_home": None,
            "actual_xg_away": None,
            "red_cards_note": red_note,
            "root_cause_analysis": cause,
            "tuning_suggestion": tuning,
            "confidence_score": conf_score,
            "clv_diff": clv_diff,
        }
        save_review(review_record)
        reviewed_list.append({**review_record, "home_team_cn": m["home_team_cn"], "away_team_cn": m["away_team_cn"], "league_name": m["league_name"]})

    return reviewed_list


def _extract_stat_float(stats: Dict[str, str], key: str) -> Optional[float]:
    val = stats.get(key)
    if val is None:
        return None
    try:
        return float(str(val).replace("%", "").strip())
    except ValueError:
        return None


# 公证期起止日期统一从 config.py 注入（v3.0: 2026-12-12 ~ 2026-12-25，保留 v2.5 与内测期历史全账）


def _evaluate_daily_parlays(
    reviews: List[Dict[str, Any]],
    odds_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    v2.5 宁缺毋滥硬核单选配串实战复盘引擎（彻底拒绝矮子里拔将军硬凑稳健串！）：
    铁律：
    1. 必须串内【全部场次全中】才算红单，错任意 1 场整单判黑（返0元，亏-100元）！
    2. 稳健 2串1 / 稳健 3串1 只认真稳胆（绿灯 + ≥70分 + 赔率 1.18~1.65），不够场次当日休战不强凑！
    3. 4串1 与 波胆2串1 明确归为「高倍娱乐彩蛋」，绝不冒充稳健主推！
    """
    out_zh = {"H": "主胜", "D": "平局", "A": "客胜"}
    icon_map = {
        "稳健 2串1": "🛡️",
        "稳带搏 2串1": "💎",
        "稳健 3串1": "🔥",
        "高倍 4串1(娱乐)": "🎰",
        "稳健 4串1": "🎰",
        "波胆2串1(3×3包围)": "🎯",
    }
    by_day_raw: Dict[str, List[Dict[str, Any]]] = {}
    rev_by_mid: Dict[str, Dict[str, Any]] = {}
    for r in reviews:
        day = str(r.get("kickoff_bjt") or r.get("reviewed_at") or "未知日期")[:10]
        by_day_raw.setdefault(day, []).append(r)
        if r.get("match_id"):
            rev_by_mid[r["match_id"]] = r

    locked_snapshots = list_parlay_snapshots()
    by_day_out: Dict[str, List[Dict[str, Any]]] = {}
    type_agg: Dict[str, Dict[str, Any]] = {}
    stake = 100.0

    def _record_agg(name: str, hit: bool, profit: Optional[float]) -> None:
        a = type_agg.setdefault(name, {"name": name, "days": 0, "hits": 0, "misses": 0, "profit": 0.0, "has_profit": False})
        a["days"] += 1
        if hit:
            a["hits"] += 1
        else:
            a["misses"] += 1
        if profit is not None:
            a["profit"] = round(a["profit"] + profit, 1)
            a["has_profit"] = True

    def _parse_top3(r: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw = r.get("top3_scores")
        if isinstance(raw, list):
            return raw
        try:
            return json.loads(r.get("top3_scores_json") or "[]")
        except Exception:
            return []

    def _make_straight_parlay(name: str, icon: str, legs: List[Dict[str, Any]], locked: bool = False) -> Dict[str, Any]:
        comb_odd = 1.0
        for x in legs:
            comb_odd *= float(x["used_odds"])
        comb_odd = round(comb_odd, 2)
        hit_cnt = sum(1 for x in legs if bool(x["outcome_hit"]))
        total_cnt = len(legs)
        # 严格全对才算红单！错1场整单直接判黑 -100元
        hit = (hit_cnt == total_cnt and total_cnt > 0)
        profit = round((comb_odd - 1.0) * stake, 1) if hit else -stake
        _record_agg(name, hit, profit)
        return {
            "name": name,
            "icon": icon,
            "kind": "straight",
            "locked": locked,
            "hit": hit,
            "hit_legs": hit_cnt,
            "total_legs": total_cnt,
            "miss_legs": total_cnt - hit_cnt,
            "combined_odds": comb_odd,
            "profit": profit,
                "legs": [
                    {
                        "match": f"{x['home_team_cn']} vs {x['away_team_cn']}",
                        "league": x.get("league_name") or "",
                        "league_code": x.get("league_code") or "",
                        "pick": f"{out_zh.get(x['recommended_outcome'], x['recommended_outcome'])} @{float(x['used_odds']):.2f}",
                        "score": f"{x['actual_home_score']}-{x['actual_away_score']}",
                        "hit": bool(x["outcome_hit"]),
                        "conf": round(float(x.get("confidence_score") or 0), 0),
                    }
                    for x in legs
                ],
        }

    for day in sorted(by_day_raw.keys(), reverse=True):
        parlays: List[Dict[str, Any]] = []

        # 优先严格核对赛前已锁死的原单（杜绝任何事后改串）
        day_snaps = locked_snapshots.get(day) or []
        if day_snaps:
            for snap in day_snaps:
                pname = snap["parlay_name"]
                if "不输" in pname:
                    continue
                s_legs = snap.get("legs") or []
                if not s_legs or not all(lg.get("match_id") in rev_by_mid for lg in s_legs):
                    continue
                if snap["parlay_kind"] == "straight":
                    grade_legs = []
                    comb_odd = 1.0
                    for lg in s_legs:
                        rv = rev_by_mid[lg["match_id"]]
                        pick_code = lg.get("pick_code") or rv["recommended_outcome"]
                        pick_odd = float(lg.get("pick_odds") or rv.get("used_odds") or 1.0)
                        comb_odd *= pick_odd
                        leg_hit = (rv["actual_outcome"] == pick_code)
                        grade_legs.append(
                            {
                                "match": lg.get("match") or f"{rv['home_team_cn']} vs {rv['away_team_cn']}",
                                "league": lg.get("league") or rv.get("league_name") or "",
                                "league_code": lg.get("league_code") or rv.get("league_code") or "",
                                "pick": f"{out_zh.get(pick_code, pick_code)} @{pick_odd:.2f}",
                                "score": f"{rv['actual_home_score']}-{rv['actual_away_score']}",
                                "hit": leg_hit,
                                "conf": round(float(lg.get("conf") or rv.get("confidence_score") or 0), 0),
                            }
                        )
                    comb_odd = round(comb_odd, 2)
                    hit_cnt = sum(1 for x in grade_legs if x["hit"])
                    hit = (hit_cnt == len(grade_legs))
                    profit = round((comb_odd - 1.0) * stake, 1) if hit else -stake
                    _record_agg(pname, hit, profit)
                    parlays.append(
                        {
                            "name": pname,
                            "icon": icon_map.get(pname, "🧩"),
                            "kind": "straight",
                            "locked": True,
                            "hit": hit,
                            "hit_legs": hit_cnt,
                            "total_legs": len(grade_legs),
                            "miss_legs": len(grade_legs) - hit_cnt,
                            "combined_odds": comb_odd,
                            "profit": profit,
                            "legs": grade_legs,
                        }
                    )
                elif snap["parlay_kind"] == "score":
                    grade_legs = []
                    for lg in s_legs:
                        rv = rev_by_mid[lg["match_id"]]
                        scores_pick = lg.get("top3") or [s.get("score", "") for s in _parse_top3(rv)[:3]]
                        act_sc = f"{rv['actual_home_score']}-{rv['actual_away_score']}"
                        leg_hit = act_sc in scores_pick
                        grade_legs.append(
                            {
                                "match": lg.get("match") or f"{rv['home_team_cn']} vs {rv['away_team_cn']}",
                                "league": lg.get("league") or rv.get("league_name") or "",
                                "league_code": lg.get("league_code") or rv.get("league_code") or "",
                                "pick": "/".join(scores_pick),
                                "score": act_sc,
                                "hit": leg_hit,
                                "conf": round(float(lg.get("conf") or rv.get("confidence_score") or 0), 0),
                            }
                        )
                    hit_cnt = sum(1 for x in grade_legs if x["hit"])
                    hit = (hit_cnt == len(grade_legs))
                    _record_agg(pname, hit, None)
                    parlays.append(
                        {
                            "name": pname,
                            "icon": "🎯",
                            "kind": "score",
                            "locked": True,
                            "hit": hit,
                            "hit_legs": hit_cnt,
                            "total_legs": len(grade_legs),
                            "miss_legs": len(grade_legs) - hit_cnt,
                            "combined_odds": None,
                            "profit": None,
                            "legs": grade_legs,
                        }
                    )
            if parlays:
                by_day_out[day] = parlays
                continue

        # 历史未锁单日期：严格按当日赛前已存预测字段还原（绝不偷看赛果）
        day_items = by_day_raw[day]
        cands = []
        for r in day_items:
            t_note = str(r.get("traffic_note") or "")
            is_conflict = ("看法" in t_note and "打架" in t_note)
            if r.get("traffic_light") == "RED" or is_conflict:
                continue
            cands.append(r)

        clean = [x for x in cands if x.get("used_odds") and float(x["used_odds"]) >= 1.18]
        clean.sort(
            key=lambda x: (
                1 if (x.get("traffic_light") == "GREEN" and float(x.get("confidence_score") or 0) >= 75 and float(x["used_odds"]) <= 1.55) else 0,
                1 if x.get("traffic_light") == "GREEN" else 0,
                float(x.get("confidence_score") or 0),
            ),
            reverse=True,
        )
        greens = [x for x in clean if x.get("traffic_light") == "GREEN"]
        # v2.5 宁缺毋滥真稳胆池：绿灯 + 把握>=70分 + 赔率 1.18~1.65（绝不拿 1.80~2.15 焦灼球硬凑稳健串！）
        strict_bankers = [
            x for x in greens
            if float(x.get("confidence_score") or 0) >= 70.0 and 1.18 <= float(x["used_odds"]) <= 1.65
        ]

        # 1. 稳健 2串1（宁缺毋滥：至少2场真稳胆才出）
        if len(strict_bankers) >= 2:
            parlays.append(_make_straight_parlay("稳健 2串1", "🛡️", strict_bankers[:2]))

        # 2. 稳带搏 2串1（至少1场真稳胆 + 1场绿灯高赔>=1.75）
        if len(strict_bankers) >= 1:
            b1 = strict_bankers[0]
            v1 = next(
                (x for x in greens if x["match_id"] != b1["match_id"] and float(x["used_odds"]) >= 1.75 and float(x.get("confidence_score") or 0) >= 58.0),
                None,
            )
            if v1:
                parlays.append(_make_straight_parlay("稳带搏 2串1", "💎", [b1, v1]))

        # 3. 稳健 3串1（宁缺毋滥：至少3场真稳胆才出）
        if len(strict_bankers) >= 3:
            parlays.append(_make_straight_parlay("稳健 3串1", "🔥", strict_bankers[:3]))

        # 4. 高倍 4串1(娱乐)（仅作彩蛋展示，不冒充稳健）
        if len(clean) >= 4:
            legs = (greens if len(greens) >= 4 else clean)[:4]
            parlays.append(_make_straight_parlay("高倍 4串1(娱乐)", "🎰", legs))

        sc_pool = []
        for x in cands:
            t3 = _parse_top3(x)
            if len(t3) >= 3:
                t3_sum = sum(float(s.get("prob") or 0) for s in t3[:3])
                tot_xg = float(x.get("final_home_xg") or 0) + float(x.get("final_away_xg") or 0)
                good = 1 if (0 < tot_xg <= 3.05 and t3_sum >= 0.28) else 0
                sc_pool.append((x, t3[:3], t3_sum, good))
        sc_pool.sort(key=lambda t: (t[3], t[2]), reverse=True)
        if len(sc_pool) >= 2:
            legs2 = sc_pool[:2]
            hit_cnt = sum(1 for t in legs2 if bool(t[0]["top3_score_hit"]))
            hit = (hit_cnt == 2)
            _record_agg("波胆2串1(3×3包围)", hit, None)
            parlays.append(
                {
                    "name": "波胆2串1(3×3包围)",
                    "icon": "🎯",
                    "kind": "score",
                    "locked": False,
                    "hit": hit,
                    "hit_legs": hit_cnt,
                    "total_legs": 2,
                    "miss_legs": 2 - hit_cnt,
                    "combined_odds": None,
                    "profit": None,
                    "legs": [
                        {
                            "match": f"{t[0]['home_team_cn']} vs {t[0]['away_team_cn']}",
                            "league": t[0].get("league_name") or "",
                            "league_code": t[0].get("league_code") or "",
                            "pick": "/".join(s.get("score", "") for s in t[1]),
                            "score": f"{t[0]['actual_home_score']}-{t[0]['actual_away_score']}",
                            "hit": bool(t[0]["top3_score_hit"]),
                            "conf": round(float(t[0].get("confidence_score") or 0), 0),
                        }
                        for t in legs2
                    ],
                }
            )

        if parlays:
            by_day_out[day] = parlays

    totals_list = []
    for name in ("稳健 2串1", "稳带搏 2串1", "稳健 3串1", "高倍 4串1(娱乐)", "波胆2串1(3×3包围)"):
        if name in type_agg:
            a = type_agg[name]
            days_n = a["days"]
            total_stake = round(days_n * stake, 1)
            total_payout = round(total_stake + a["profit"], 1) if a["has_profit"] else None
            totals_list.append(
                {
                    "name": name,
                    "days": days_n,
                    "hits": a["hits"],
                    "misses": a["misses"],
                    "acc": round(a["hits"] / days_n, 4) if days_n else 0.0,
                    "stake": total_stake if a["has_profit"] else None,
                    "payout": total_payout,
                    "profit": a["profit"] if a["has_profit"] else None,
                    "roi": round(a["profit"] / total_stake * 100.0, 1) if (a["has_profit"] and total_stake > 0) else None,
                }
            )

    return {"totals": totals_list, "by_day": by_day_out}


def summarize_review_performance(reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总一周实盘复盘战绩指标（含按把握度星级分层命中率 & 平均 CLV 检验）"""
    n = len(reviews)
    if n == 0:
        return {
            "total": 0,
            "outcome_hits": 0,
            "outcome_acc": 0.0,
            "top3_hits": 0,
            "top3_acc": 0.0,
            "exact_top1_hits": 0,
            "avg_brier": 0.0,
            "luck_misses": 0,
            "model_misses": 0,
            "upset_saves": 0,
            "avg_clv": None,
            "tier_stats": {},
        }
    hits = sum(r["outcome_hit"] for r in reviews)
    top3 = sum(r["top3_score_hit"] for r in reviews)
    top1 = sum(r["exact_top1_hit"] for r in reviews)
    brier = round(sum(r["brier_score"] for r in reviews) / n, 4)
    luck = sum(1 for r in reviews if r["attribution_type"] == "VARIANCE_LUCK")
    miss = sum(1 for r in reviews if r["attribution_type"] == "MODEL_OR_INTEL_MISS")
    saves = sum(r.get("upset_alert_useful", 0) for r in reviews)

    clvs = [r["clv_diff"] for r in reviews if r.get("clv_diff") is not None]
    avg_clv = round(sum(clvs) / len(clvs), 2) if clvs else None

    # 按把握度星级分层检验（验证咱们的把握度排序公式是否真有效！）
    buckets = {
        "高把握(≥68分)": [r for r in reviews if (r.get("confidence_score") or 50) >= 68],
        "中把握(55-67分)": [r for r in reviews if 55 <= (r.get("confidence_score") or 50) < 68],
        "低把握/红灯(<55分)": [r for r in reviews if (r.get("confidence_score") or 50) < 55],
    }
    tier_stats = {}
    for label, grp in buckets.items():
        if grp:
            tier_stats[label] = {
                "total": len(grp),
                "hits": sum(x["outcome_hit"] for x in grp),
                "acc": round(sum(x["outcome_hit"] for x in grp) / len(grp), 4),
            }

    # 全玩法长期命中率统计 + 单场 100 元均注真实盈亏 ROI 账本（含 v3.0 可执行精选独立账本 & 大小球/双选）
    dc_hits = 0
    o25_hits = 0
    o25_total = 0
    o25_feat_hits = 0
    o25_feat_total = 0
    green_total = 0
    green_hits = 0
    stake_unit = 100.0
    flat_stake = 0.0
    flat_return = 0.0
    high_stake = 0.0
    high_return = 0.0
    exec_revs: List[Dict[str, Any]] = []

    # 一次性查出各场最新欧赔用于计算均注真实收益
    odds_map: Dict[str, Dict[str, Any]] = {}
    match_ids = [r["match_id"] for r in reviews if r.get("match_id")]
    if match_ids:
        with get_conn() as conn:
            for mid in set(match_ids):
                row = conn.execute(
                    "SELECT home_odds, draw_odds, away_odds FROM odds_snapshots WHERE match_id=? ORDER BY captured_at DESC LIMIT 1",
                    (mid,),
                ).fetchone()
                if row:
                    odds_map[mid] = dict(row)

    odds_key_map = {"H": "home_odds", "D": "draw_odds", "A": "away_odds"}
    for r in reviews:
        hg, ag = int(r["actual_home_score"]), int(r["actual_away_score"])
        ph = float(r.get("final_prob_home") or 0)
        pa = float(r.get("final_prob_away") or 0)
        if ph >= pa:
            dc_hits += 1 if hg >= ag else 0
        else:
            dc_hits += 1 if ag >= hg else 0
        if r.get("traffic_light") == "GREEN":
            green_total += 1
            green_hits += int(r["outcome_hit"])
        if r.get("over_25_prob") is not None:
            o25_p = float(r["over_25_prob"])
            pred_o25 = o25_p >= 0.5
            actual_o25 = (hg + ag) >= 3
            o25_total += 1
            o25_hits += 1 if (pred_o25 == actual_o25) else 0
            if o25_p >= 0.58:
                o25_feat_total += 1
                o25_feat_hits += 1 if actual_o25 else 0

        # 单场 100 元均注测算（按主推胜平负实际欧赔）
        rec_out = r.get("recommended_outcome")
        od_row = odds_map.get(r.get("match_id") or "")
        used_odds = od_row.get(odds_key_map.get(rec_out, "")) if od_row else None
        if used_odds and float(used_odds) > 1.0:
            used_odds = float(used_odds)
            profit = round((used_odds - 1.0) * stake_unit, 1) if r["outcome_hit"] else -stake_unit
            r["used_odds"] = round(used_odds, 2)
            r["flat_profit"] = profit
            flat_stake += stake_unit
            flat_return += (used_odds * stake_unit) if r["outcome_hit"] else 0.0
            if (r.get("confidence_score") or 0) >= 68:
                high_stake += stake_unit
                high_return += (used_odds * stake_unit) if r["outcome_hit"] else 0.0
        else:
            r["used_odds"] = None
            r["flat_profit"] = None

        # v3.1 可执行精选单认定：🟢绿灯 + 把握度 >=60分 + 赔率 >=1.45（剔除 <1.45 低赔蚊子肉，107场实盘验证 ROI +11.6% → +23.6%）
        has_valid_exec_odds = (r.get("used_odds") is None) or (float(r["used_odds"]) >= V31_EXEC_MIN_ODDS)
        if r.get("traffic_light") == "GREEN" and float(r.get("confidence_score") or 0) >= V30_EXEC_MIN_SCORE and has_valid_exec_odds:
            r["is_executable"] = True
            exec_revs.append(r)
        else:
            r["is_executable"] = False

    def _calc_group_stats(grp: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not grp:
            return None
        gn = len(grp)
        gh = sum(int(x["outcome_hit"]) for x in grp)
        gt3 = sum(int(x["top3_score_hit"]) for x in grp)
        gt1 = sum(int(x["exact_top1_hit"]) for x in grp)
        pfts = [float(x["flat_profit"]) for x in grp if x.get("flat_profit") is not None]
        g_profit = round(sum(pfts), 1) if pfts else None
        g_roi = round(sum(pfts) / (len(pfts) * stake_unit) * 100.0, 1) if pfts else None
        return {
            "total": gn,
            "hits": gh,
            "acc": round(gh / gn, 4),
            "top3_hits": gt3,
            "top3_acc": round(gt3 / gn, 4),
            "exact_top1_hits": gt1,
            "flat_profit": g_profit,
            "flat_roi": g_roi,
        }

    ucl_revs = [r for r in reviews if r.get("league_code") == "UCL"]
    top5_revs = [r for r in reviews if r.get("league_code") != "UCL"]
    audit_revs = [r for r in reviews if str(r.get("kickoff_bjt") or "")[:10] >= AUDIT_START_DATE]
    prev_audit_revs = [
        r for r in reviews
        if PREV_AUDIT_START_DATE <= str(r.get("kickoff_bjt") or "")[:10] < AUDIT_START_DATE
    ]
    beta_revs = [r for r in reviews if str(r.get("kickoff_bjt") or "")[:10] < PREV_AUDIT_START_DATE]
    ucl_summary = _calc_group_stats(ucl_revs)
    top5_summary = _calc_group_stats(top5_revs)
    audit_summary = _calc_group_stats(audit_revs)
    audit_exec_summary = _calc_group_stats([r for r in audit_revs if r.get("is_executable")])
    prev_audit_summary = _calc_group_stats(prev_audit_revs)
    beta_summary = _calc_group_stats(beta_revs)
    executable_summary = _calc_group_stats(exec_revs)

    league_stats: Dict[str, Dict[str, Any]] = {}
    for code, cname in (
        ("UCL", "欧冠"),
        ("EPL", "英超"),
        ("LALIGA", "西甲"),
        ("SERIEA", "意甲"),
        ("BUNDESLIGA", "德甲"),
        ("LIGUE1", "法甲"),
    ):
        sub = [r for r in reviews if r.get("league_code") == code]
        st = _calc_group_stats(sub)
        if st:
            league_stats[code] = {"league_code": code, "league_name": cname, **st}

    flat_profit = round(flat_return - flat_stake, 1) if flat_stake > 0 else None
    flat_roi = round((flat_return - flat_stake) / flat_stake * 100.0, 1) if flat_stake > 0 else None
    high_profit = round(high_return - high_stake, 1) if high_stake > 0 else None
    high_roi = round((high_return - high_stake) / high_stake * 100.0, 1) if high_stake > 0 else None
    parlay_review = _evaluate_daily_parlays(reviews, odds_map)
    parlay_review_ucl = _evaluate_daily_parlays(ucl_revs, odds_map) if ucl_revs else {"totals": [], "by_day": {}}
    parlay_review_top5 = _evaluate_daily_parlays(top5_revs, odds_map) if top5_revs else {"totals": [], "by_day": {}}

    return {
        "total": n,
        "outcome_hits": hits,
        "outcome_acc": round(hits / n, 4),
        "double_chance_hits": dc_hits,
        "double_chance_acc": round(dc_hits / n, 4),
        "ou25_total": o25_total,
        "ou25_hits": o25_hits,
        "ou25_acc": round(o25_hits / o25_total, 4) if o25_total else None,
        "ou25_featured_total": o25_feat_total,
        "ou25_featured_hits": o25_feat_hits,
        "ou25_featured_acc": round(o25_feat_hits / o25_feat_total, 4) if o25_feat_total else None,
        "green_total": green_total,
        "green_hits": green_hits,
        "green_acc": round(green_hits / green_total, 4) if green_total else None,
        "executable_summary": executable_summary,
        "top3_hits": top3,
        "top3_acc": round(top3 / n, 4),
        "exact_top1_hits": top1,
        "avg_brier": brier,
        "luck_misses": luck,
        "model_misses": miss,
        "upset_saves": saves,
        "avg_clv": avg_clv,
        "tier_stats": tier_stats,
        "flat_profit": flat_profit,
        "flat_roi": flat_roi,
        "high_tier_profit": high_profit,
        "high_tier_roi": high_roi,
        "ucl_summary": ucl_summary,
        "top5_summary": top5_summary,
        "audit_start_date": AUDIT_START_DATE,
        "audit_end_date": AUDIT_END_DATE,
        "prev_audit_start_date": PREV_AUDIT_START_DATE,
        "audit_summary": audit_summary,
        "audit_exec_summary": audit_exec_summary,
        "prev_audit_summary": prev_audit_summary,
        "beta_summary": beta_summary,
        "league_stats": league_stats,
        "parlay_review": parlay_review,
        "parlay_review_ucl": parlay_review_ucl,
        "parlay_review_top5": parlay_review_top5,
    }
