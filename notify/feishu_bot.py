"""
飞书自定义机器人推送模块（支持 Interactive Card 交互卡片 + 可选签名校验）
支持三种核心卡片场景：
1. 每日焦点赛程《初判简报》汇总卡片（一段推送）
2. 单场《临场首发与盘口终审》重点预警卡片（二段推送）
3. 《每日赛后核对与复盘报告》卡片（赛后闭环推送）
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from config import load_settings


def _gen_sign(secret: str, timestamp: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def send_feishu_card(
    card_content: Dict[str, Any],
    webhook_url: Optional[str] = None,
    secret: Optional[str] = None,
) -> Dict[str, Any]:
    """向飞书自定义机器人发送 Interactive Card（优先读取云端环境变量，其次读取本地设置）"""
    settings = load_settings()
    url = (
        webhook_url
        or os.environ.get("FEISHU_WEBHOOK")
        or settings.get("feishu_webhook")
        or ""
    ).strip()
    sec = (
        secret
        if secret is not None
        else (os.environ.get("FEISHU_SECRET") or settings.get("feishu_secret") or "")
    ).strip()

    if not url:
        return {"ok": False, "error": "尚未配置飞书机器人 Webhook 地址，请先在网页【设置】中填写。"}

    payload: Dict[str, Any] = {
        "msg_type": "interactive",
        "card": card_content,
    }
    if sec:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _gen_sign(sec, ts)

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(url, json=payload)
            data = resp.json()
            if resp.status_code == 200 and data.get("code", 0) == 0:
                return {"ok": True, "response": data}
            return {"ok": False, "error": f"飞书返回异常：{data}"}
    except Exception as e:
        return {"ok": False, "error": f"飞书推送失败：{e}"}


def build_daily_brief_card(items: List[Dict[str, Any]], title_suffix: str = "每日焦点初判简报") -> Dict[str, Any]:
    """构建多场次汇总交互卡片（按综合把握度评分从高到低排序，手机端一眼看懂主攻与避坑）"""
    from engine.predictor import compute_confidence_score

    elements: List[Dict[str, Any]] = []
    light_icon = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}
    out_label = {"H": "主胜", "D": "平局", "A": "客胜"}

    # 计算每场把握度分并按从高到低排序
    enriched = []
    for entry in items:
        conf = compute_confidence_score(entry["prediction"])
        enriched.append({**entry, "conf": conf})
    enriched.sort(key=lambda x: x["conf"]["score"], reverse=True)

    # 顶部增加推荐排序总览速查
    top_names = [
        f"第{i+1}稳：{e['match']['home_team_cn']} vs {e['match']['away_team_cn']}（{e['conf']['score']:.0f}分）"
        for i, e in enumerate(enriched[:3])
    ]
    elements.append(
        {
            "tag": "div",
            "text": {
                "tag": "lark_md",
                "content": (
                    "🏆 **本轮把握度排序：从高到低（红灯高危场次已自动压至榜尾）**\n"
                    + " · ".join(top_names)
                ),
            },
        }
    )
    elements.append({"tag": "hr"})

    for idx, entry in enumerate(enriched[:12]):
        m = entry["match"]
        p = entry["prediction"]
        conf = entry["conf"]
        top3 = json.loads(p.get("top3_scores_json") or "[]")
        top3_str = " / ".join(f"{x['score']}({x['prob']*100:.0f}%)" for x in top3)
        icon = light_icon.get(p.get("traffic_light", "GREEN"), "🟢")
        rec = out_label.get(p.get("recommended_outcome", "H"), "主胜")
        lock_tag = "🔒已锁盘" if p.get("is_locked") else "初判"

        # v1.5 体彩五大玩法、EV 价值与免费伤停/近5场速览
        lot = json.loads(p.get("lottery_json") or "{}")
        ev_info = json.loads(p.get("value_ev_json") or "{}")
        ni = json.loads(p.get("news_injuries_json") or "{}")

        extra_lines = []
        if conf.get("play_advice"):
            extra_lines.append(f"• 实战思路：{conf['play_advice']}")

        if lot:
            rq_m1 = lot.get("handicap_minus1") or {}
            rq_p1 = lot.get("handicap_plus1") or {}
            tg_best = lot.get("best_total_goals_range") or {}
            rec_hc = lot.get("recommended_handicap")
            if p["final_prob_home"] >= p["final_prob_away"]:
                rq_txt = f"让球(-1)：主赢2球+ {rq_m1.get('win',0)*100:.0f}% / 刚好赢1球 {rq_m1.get('draw',0)*100:.0f}%"
            else:
                rq_txt = f"受让(+1)：客赢2球+ {rq_p1.get('lose',0)*100:.0f}% / 刚好赢1球 {rq_p1.get('draw',0)*100:.0f}%"
            tg_txt = f"总进球最可能 {tg_best.get('range','')}({tg_best.get('prob',0)*100:.0f}%)" if tg_best else ""
            hc_txt = f" | 🎯体彩让球单选：**{rec_hc['label']}({rec_hc['prob']*100:.0f}%)**" if rec_hc else ""
            extra_lines.append(f"• 常见玩法：{rq_txt} | {tg_txt}{hc_txt}")

        best_val = ev_info.get("best_value")
        if best_val:
            extra_lines.append(
                f"• 💎 赔率划算提醒(正EV)：{best_val['label']} 赔率 {best_val['odds']} 偏高（性价比 +{best_val['ev_pct']:.1f}%，娱乐轻仓即可）"
            )

        l5 = ni.get("last_five") or {}
        injs = ni.get("injuries") or []
        info_bits = []
        if l5.get("home") or l5.get("away"):
            info_bits.append(f"近5场：主[{l5.get('home') or '-'}] / 客[{l5.get('away') or '-'}]")
        if injs:
            info_bits.append("伤停名单：" + "、".join(injs[:4]))
        if info_bits:
            extra_lines.append("• 赛前速览：" + " | ".join(info_bits))

        extra_md = ("\n" + "\n".join(extra_lines)) if extra_lines else ""

        exec_tag = "🎯可执行精选" if conf.get("is_executable") else ("🔥大2.5精选" if conf.get("is_ou25_featured") else "👀观望/2选1")
        md = (
            f"**No.{idx+1}  {conf['stars']} 把握度 {conf['score']:.0f}分（{exec_tag}）**\n"
            f"**[{m['league_name']}] {m['home_team_cn']} vs {m['away_team_cn']}**  {m['kickoff_bjt']}  {icon} {lock_tag}\n"
            f"• 胜负概率：主胜 **{p['final_prob_home']*100:.1f}%** | 平局 **{p['final_prob_draw']*100:.1f}%** | 客胜 **{p['final_prob_away']*100:.1f}%**  →  **看好：{rec}**\n"
            f"• 最可能3个比分：{top3_str}（预计进球 {p['final_home_xg']:.2f} : {p['final_away_xg']:.2f} · 大2.5球 {p.get('over_25_prob',0)*100:.0f}%）"
            f"{extra_md}\n"
            f"• 为什么排第{idx+1}：{conf['reason']}\n"
            f"• 赔率体检：{p.get('traffic_note', '')}"
        )
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": md}})
        if idx < len(enriched[:12]) - 1:
            elements.append({"tag": "hr"})

    elements.append(
        {
            "tag": "note",
            "elements": [
                {
                    "tag": "plain_text",
                    "content": "手机随时直看全站与5×5热力图：https://felix82430.github.io/football-predictor/ | 🟢稳健共振 🟡分歧看首发 🔴高危慎碰",
                }
            ],
        }
    )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"⚽ 足球量化情报官 v3.0 · {title_suffix}"},
            "template": "blue",
        },
        "elements": elements,
    }


def build_single_final_card(match: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    """构建单场《临场终审》详细卡片（含加减分明细账）"""
    top3 = json.loads(pred.get("top3_scores_json") or "[]")
    intel_items = json.loads(pred.get("intel_items_json") or "[]")
    light = pred.get("traffic_light", "GREEN")
    header_color = {"GREEN": "green", "YELLOW": "orange", "RED": "red"}.get(light, "blue")
    out_zh = {"H": f"主胜（{match['home_team_cn']}）", "D": "平局", "A": f"客胜（{match['away_team_cn']}）"}.get(
        pred["recommended_outcome"], ""
    )

    intel_lines = []
    for it in intel_items:
        intel_lines.append(
            f"- **{it.get('label')}**（主 {it.get('home_delta',0)*100:+.1f}% / 客 {it.get('away_delta',0)*100:+.1f}%）：{it.get('reason')}"
        )
    intel_md = "\n".join(intel_lines) if intel_lines else "- 未触发额外动态加减分（纯数理底盘）"

    body = (
        f"**赛事**：[{match['league_name']}] {match['home_team_cn']} vs {match['away_team_cn']}\n"
        f"**开球（北京时间）**：{match['kickoff_bjt']} | **阶段**：{'临场终审 🔒' if pred.get('stage')=='FINAL' else '赛前初判'}\n\n"
        f"**📊 最终胜平负概率**\n"
        f"主胜 **{pred['final_prob_home']*100:.1f}%** | 平局 **{pred['final_prob_draw']*100:.1f}%** | 客胜 **{pred['final_prob_away']*100:.1f}%**\n"
        f"**🎯 主推方向**：**{out_zh}**\n"
        f"**🔢 Top 3 比分**：" + " / ".join(f"**{x['score']}**({x['prob']*100:.1f}%)" for x in top3) + "\n"
        f"**⚽ 预期进球**：{pred['final_home_xg']:.2f} : {pred['final_away_xg']:.2f}（大2.5球 {pred.get('over_25_prob',0)*100:.1f}%）\n\n"
        f"**🧾 情报加减分明细账**\n{intel_md}\n\n"
        f"**📈 盘口与红绿灯体检**\n{pred.get('odds_trend_note','')}\n{pred.get('traffic_note','')}"
    )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {
                "tag": "plain_text",
                "content": f"⚽ {'临场终审' if pred.get('stage')=='FINAL' else '深度研报'}：{match['home_team_cn']} vs {match['away_team_cn']}",
            },
            "template": header_color,
        },
        "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": body}}],
    }


def build_review_report_card(summary: Dict[str, Any], reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    """构建《每日赛后核对与复盘报告》飞书卡片"""
    tier_lines = []
    for k, v in (summary.get("tier_stats") or {}).items():
        tier_lines.append(f"{k}：{v['hits']}/{v['total']}（{v['acc']*100:.1f}%）")
    tier_md = ("\n**按把握度分层表现**：" + " | ".join(tier_lines)) if tier_lines else ""
    gr_md = (
        f" | **🟢绿灯单选命中**：**{summary['green_hits']}/{summary['green_total']}（{summary['green_acc']*100:.1f}%）**"
        if summary.get("green_acc") is not None
        else ""
    )
    clv_md = (
        f"\n**临场赔率涨跌(CLV)**：{'大资金跟着看好(跑赢临场) ' if summary['avg_clv']>=0 else '临场略被看衰 '}{summary['avg_clv']:+.2f}%"
        if summary.get("avg_clv") is not None
        else ""
    )
    roi_md = (
        f"\n**💰 单场均注100元账本**：累计 **{summary['flat_profit']:+.1f}元 · 回报率(ROI) {summary['flat_roi']:+.1f}%**"
        + (
            f"（仅跟高把握≥68分：{summary['high_tier_profit']:+.1f}元 · ROI {summary['high_tier_roi']:+.1f}%）"
            if summary.get("high_tier_profit") is not None
            else ""
        )
        if summary.get("flat_profit") is not None
        else ""
    )

    split_lines = []
    us = summary.get("ucl_summary")
    ts = summary.get("top5_summary")
    if us:
        u_p = f" · 均注100元 {us['flat_profit']:+.1f}元(ROI {us['flat_roi']:+.1f}%)" if us.get("flat_profit") is not None else ""
        split_lines.append(f"⭐ **欧冠专属**：{us['hits']}/{us['total']}（{us['acc']*100:.1f}%）· Top3 {us['top3_hits']}/{us['total']}{u_p}")
    if ts:
        t_p = f" · 均注100元 {ts['flat_profit']:+.1f}元(ROI {ts['flat_roi']:+.1f}%)" if ts.get("flat_profit") is not None else ""
        split_lines.append(f"🌍 **五大联赛**：{ts['hits']}/{ts['total']}（{ts['acc']*100:.1f}%）· Top3 {ts['top3_hits']}/{ts['total']}{t_p}")
    split_md = ("\n" + "\n".join(split_lines)) if split_lines else ""

    exs = summary.get("executable_summary")
    exec_md = (
        f"\n**🎯 可执行精选账本(🟢≥60分)**：**{exs['hits']}/{exs['total']}（{exs['acc']*100:.1f}%）**"
        + (f" · 均注100元 **{exs['flat_profit']:+.1f}元 (ROI {exs['flat_roi']:+.1f}%)**" if exs.get("flat_profit") is not None else "")
        if exs
        else ""
    )
    ou_md = (
        f" | **⚽ 大小球2.5**：**{summary['ou25_hits']}/{summary['ou25_total']}（{summary['ou25_acc']*100:.1f}%）**"
        if summary.get("ou25_acc") is not None
        else ""
    )

    header_md = (
        f"**累计复盘场次**：**{summary['total']}** 场{gr_md}{ou_md}\n"
        f"**胜平负单选(3选1)命中率**：**{summary['outcome_acc']*100:.1f}%**（{summary['outcome_hits']}/{summary['total']}）\n"
        f"**前3候选比分(Top3)猜中**：**{summary['top3_acc']*100:.1f}%**（{summary['top3_hits']}/{summary['total']}，第1首选直中 {summary['exact_top1_hits']} 场）"
        f"{exec_md}{split_md}\n"
        f"**没猜中的原因拆解**：场面占优/前75分钟红牌运气差 {summary['luck_misses']} 场 | 模型需改进 {summary['model_misses']} 场 | 黄红灯提前避雷 {summary['upset_saves']} 次"
        f"{tier_md}{roi_md}{clv_md}"
    )

    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": header_md}},
    ]

    # v2.3 飞书每日复盘卡片【🧩 推荐配串实战复盘】（硬核单选，必须全中才算红，错1场整单黑 -100元）
    pr = summary.get("parlay_review") or {}
    pr_by_day = pr.get("by_day") or {}
    pr_totals = pr.get("totals") or []
    if pr_by_day:
        latest_day = sorted(pr_by_day.keys(), reverse=True)[0]
        day_lines = [f"**🧩 {latest_day} 推荐配串实战核对**（硬核3选1 · 必须全中才算红单，错1场整单黑）"]
        for p_item in pr_by_day[latest_day]:
            st_icon = "✅全中红单" if p_item["hit"] else f"❌错{p_item.get('miss_legs', 1)}场·整单黑"
            odd_txt = f" · {p_item['combined_odds']}倍" if p_item.get("combined_odds") else ""
            pft_txt = f" · 每单100元 **{p_item['profit']:+.1f}元**" if p_item.get("profit") is not None else ""
            legs_txt = " + ".join(
                f"{'✅' if lg['hit'] else '❌'}{lg['match']}({lg['pick']}|实果{lg['score']})"
                for lg in p_item["legs"]
            )
            day_lines.append(f"• {p_item['icon']} **{p_item['name']}** {st_icon}{odd_txt}{pft_txt}\n  {legs_txt}")
        if pr_totals:
            sum_bits = []
            for t in pr_totals:
                p_bit = f"({t['profit']:+.0f}元)" if t.get("profit") is not None else ""
                sum_bits.append(f"{t['name']} {t['hits']}红{t.get('misses', t['days']-t['hits'])}黑{p_bit}")
            day_lines.append("**累计配串(全中才算红)**：" + " | ".join(sum_bits))
        elements.append({"tag": "hr"})
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(day_lines)}})

    elements.append({"tag": "hr"})

    for idx, r in enumerate(reviews[:9], 1):
        out_tag = "胜平负✅猜中" if r["outcome_hit"] else ("胜平负❌未中(🎲运气/红牌)" if r["attribution_type"] == "VARIANCE_LUCK" else "胜平负❌未中")
        score_tag = "🎯第1首选比分直中" if r.get("exact_top1_hit") else ("🎯前3比分猜中" if r["top3_score_hit"] else "比分❌未中")
        conf_txt = f"把握{(r.get('confidence_score') or 0):.0f}分"
        pft_txt = f" | 均注100元 {r['flat_profit']:+.1f}元" if r.get("flat_profit") is not None else ""
        md = (
            f"**No.{idx}（{conf_txt}）[{r['league_name']}] {r['home_team_cn']} {r['actual_home_score']}-{r['actual_away_score']} {r['away_team_cn']}**\n"
            f"• 核对结果：**{out_tag}** ｜ **{score_tag}**{pft_txt}\n"
            f"• 复盘：{r['root_cause_analysis']}\n"
            f"• 改进建议：{r.get('tuning_suggestion', '')}"
        )
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": md}})

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": "📋 每日赛后核对与归因复盘报告"},
            "template": "purple",
        },
        "elements": elements,
    }
