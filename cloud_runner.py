"""
GitHub Actions 0成本云端定时任务入口脚本
即使本地电脑彻底关机，云端依然按北京时间准点自动推送到手机飞书：
- daily_noon    : 每日 12:00 午间初判简报
- daily_evening : 每日 20:00 晚间盘口更新简报
- prematch_1h   : 赛前 1 小时窗口精准巡检（拉取官方首发 + 最终临场盘口 + 锁单推送）
- daily_review  : 次日 09:00~09:30 自动核对昨晚完场比分 + 归因复盘推送
- auto          : 根据当前北京时间自动匹配应执行的任务（供统一 cron 调用）
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from config import (
    LEAGUES,
    MODEL_VERSION_LABEL,
    V30_PREMATCH_FORCE_LOCK_MIN,
    V30_PREMATCH_LOCK_WINDOW_MIN,
    load_settings,
)
from data_sources.espn_client import fetch_league_scoreboard
from database import (
    get_conn,
    get_latest_prediction,
    get_odds_history,
    has_auto_pushed,
    init_db,
    insert_odds_snapshot,
    list_matches_with_predictions,
    list_reviews,
    mark_auto_pushed,
    mark_feishu_pushed,
    prune_redundant_predictions,
    upsert_match,
)
from engine.predictor import ENGINE_CACHE, predict_match
from engine.review_engine import review_finished_matches, summarize_review_performance
from notify.feishu_bot import (
    build_daily_brief_card,
    build_review_report_card,
    build_single_final_card,
    send_feishu_card,
)

BJT = timezone(timedelta(hours=8))


def sync_quick(days_back: int = 2, days_ahead: int = 3) -> Dict[str, int]:
    settings = load_settings()
    enabled = settings.get("enabled_leagues") or list(LEAGUES.keys())
    total, snaps = 0, 0
    for code in enabled:
        matches = fetch_league_scoreboard(code, days_back=days_back, days_ahead=days_ahead)
        for m in matches:
            upsert_match(m)
            total += 1
            odds = m.get("odds") or {}
            if odds.get("open_home_odds") and odds.get("open_draw_odds") and odds.get("open_away_odds"):
                with get_conn() as conn:
                    cnt = conn.execute(
                        "SELECT COUNT(*) FROM odds_snapshots WHERE match_id=?", (m["match_id"],)
                    ).fetchone()[0]
                if cnt == 0:
                    if insert_odds_snapshot(
                        match_id=m["match_id"],
                        source=f"{odds.get('source', 'ESPN')}(初盘)",
                        home_odds=odds["open_home_odds"],
                        draw_odds=odds["open_draw_odds"],
                        away_odds=odds["open_away_odds"],
                        asian_handicap=odds.get("asian_handicap"),
                        over_under_line=odds.get("over_under_line"),
                    ):
                        snaps += 1
            if odds.get("home_odds") and odds.get("draw_odds") and odds.get("away_odds"):
                if insert_odds_snapshot(
                    match_id=m["match_id"],
                    source=odds.get("source", "ESPN"),
                    home_odds=odds["home_odds"],
                    draw_odds=odds["draw_odds"],
                    away_odds=odds["away_odds"],
                    asian_handicap=odds.get("asian_handicap"),
                    over_under_line=odds.get("over_under_line"),
                    over_odds=odds.get("over_odds"),
                    under_odds=odds.get("under_odds"),
                ):
                    snaps += 1
    return {"synced_matches": total, "new_odds_snapshots": snaps}


def run_daily_brief(slot_tag: str, label: str, force: bool = False) -> Dict[str, Any]:
    now_bjt = datetime.now(BJT)
    push_key = f"cloud_brief_{now_bjt.strftime('%Y-%m-%d')}_{slot_tag}"
    if not force and has_auto_pushed(push_key):
        return {"ok": True, "skipped": True, "reason": f"今日 {label} 已推送过"}

    sync_res = sync_quick(days_back=1, days_ahead=5)
    now_utc = datetime.now(timezone.utc)
    rows = list_matches_with_predictions(status="SCHEDULED", limit=150)

    # 筛选未来 28 小时内开球的五大联赛/欧冠比赛；若遇休赛日无比赛，自动顺延看 54 小时预告（绝不静默失联！）
    target_rows = []
    preview_mode = False
    for r in rows:
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
        except Exception:
            continue
        hours_left = (kdt - now_utc).total_seconds() / 3600.0
        if 0.5 <= hours_left <= 28.0:
            target_rows.append(r)

    if not target_rows:
        preview_mode = True
        for r in rows:
            try:
                kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
            except Exception:
                continue
            hours_left = (kdt - now_utc).total_seconds() / 3600.0
            if 0.5 <= hours_left <= 54.0:
                target_rows.append(r)
        target_rows = target_rows[:6]

    if not target_rows:
        # 哪怕未来 54 小时真没赛程，也发一条轻提示卡片，确认机器人在线没挂掉
        ping_card = {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": f"⚽ {now_bjt.strftime('%m月%d日')} {label} · 休赛日在线报平安"}, "template": "grey"},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "近 48 小时五大联赛与欧冠暂无比赛，云端机器人正常运行中，有焦点赛程会自动第一时间推送给您。\n📱 随时查看历史战绩与复盘：https://felix82430.github.io/football-predictor/"}}],
        }
        res = send_feishu_card(ping_card)
        if not force and res.get("ok"):
            mark_auto_pushed(push_key, "DAILY_BRIEF", "休赛日已发在线报平安")
        return {"ok": res.get("ok"), "count": 0, "sync": sync_res, "feishu": res, "note": "休赛日已发在线报平安"}

    ENGINE_CACHE.ensure_loaded()
    bundle: List[Dict[str, Any]] = []
    for r in target_rows:
        existing = get_latest_prediction(r["match_id"])
        # v3.0 严守锁单铁律：已锁单(is_locked=1)的比赛直接复用原单，绝不在日常简报中事后覆盖！
        if existing and int(existing.get("is_locked") or 0) == 1:
            bundle.append({"match": r, "prediction": existing})
            continue
        manual_intel = []
        if existing:
            prev_intel = json.loads(existing.get("intel_items_json") or "[]")
            manual_intel = [
                x for x in prev_intel
                if x.get("source_name") not in ("自动赛程体能计算器", "Open-Meteo气象 + 历史裁判档案")
            ]
        pred = predict_match(
            r,
            ai_intel_items=manual_intel if manual_intel else None,
            stage="PREMATCH",
            lock=False,
            fetch_live_summary=True,
        )
        bundle.append({"match": r, "prediction": pred})

    title_extra = f"{now_bjt.strftime('%m月%d日')} {label}·休赛日下轮预告（{len(bundle)}场）" if preview_mode else f"{now_bjt.strftime('%m月%d日')} {label}（共{len(bundle)}场）"
    card = build_daily_brief_card(
        bundle,
        title_suffix=title_extra,
    )
    res = send_feishu_card(card)
    if res.get("ok"):
        for item in bundle:
            mark_feishu_pushed(item["prediction"]["id"])
        # 仅正式定时任务写入正式打卡键；手动 force 测试绝不占用正式打卡名额
        if not force:
            mark_auto_pushed(push_key, "DAILY_BRIEF", f"{label} 推送 {len(bundle)} 场")
    return {"ok": res.get("ok"), "count": len(bundle), "feishu": res, "sync": sync_res}


def run_prematch_1h(force: bool = False) -> Dict[str, Any]:
    """
    v3.0 抗断档 5 小时提前锁单巡检（彻底根治 23:00~03:00 GitHub Actions 免费队列漏锁盘问题）：
    - 距开球 1 ~ 300 分钟（5 小时）纳入锁单检查；
    - 距开球 90 ~ 300 分钟：只要已有盘口快照即立刻提前锁盘（is_locked=1）；
    - 距开球 1 ~ 90 分钟：无论是否有最新盘口，一律强制兜底锁盘；
    - 落库前二次检查开球截止（kickoff_utc > now_utc），绝不赛后补锁。
    """
    sync_res = sync_quick(days_back=0, days_ahead=2)
    now_utc = datetime.now(timezone.utc)
    rows = list_matches_with_predictions(status="SCHEDULED", limit=150)

    due = []
    for r in rows:
        push_key = f"prematch_1h_{r['match_id']}"
        existing = get_latest_prediction(r["match_id"])
        already_locked = bool(existing and int(existing.get("is_locked") or 0) == 1)
        if not force and already_locked and has_auto_pushed(push_key):
            continue
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
        except Exception:
            continue
        mins_left = (kdt - now_utc).total_seconds() / 60.0
        if not (1.0 <= mins_left <= float(V30_PREMATCH_LOCK_WINDOW_MIN)):
            continue
        # 距开球 >90 分钟需有真实赔率才提前锁单；<=90 分钟无条件强制兜底锁单
        if mins_left > float(V30_PREMATCH_FORCE_LOCK_MIN):
            odds_hist = get_odds_history(r["match_id"])
            if not odds_hist:
                continue
        due.append((mins_left, r, kdt))

    if not due:
        return {"ok": True, "count": 0, "note": "当前无处于赛前5小时锁单窗口的比赛，极速退出节省云端额度", "sync": sync_res}

    ENGINE_CACHE.ensure_loaded()
    bundle: List[Dict[str, Any]] = []
    for mins_left, r, kdt in due:
        # 二次开球截止硬校验：若拉取耗时导致已开球，绝不事后补锁
        if datetime.now(timezone.utc) >= kdt:
            continue
        existing = get_latest_prediction(r["match_id"])
        if existing and int(existing.get("is_locked") or 0) == 1 and not force:
            bundle.append({"match": r, "prediction": existing})
            continue
        manual_intel = []
        if existing:
            prev_intel = json.loads(existing.get("intel_items_json") or "[]")
            manual_intel = [
                x for x in prev_intel
                if x.get("source_name") not in ("自动赛程体能计算器", "Open-Meteo气象 + 历史裁判档案")
            ]
        pred = predict_match(
            r,
            ai_intel_items=manual_intel,
            stage="FINAL",
            lock=True,
            fetch_live_summary=True,
        )
        bundle.append({"match": r, "prediction": pred})

    if not bundle:
        return {"ok": True, "count": 0, "note": "窗口内场次已开球或跳过", "sync": sync_res}

    if len(bundle) == 1:
        card = build_single_final_card(bundle[0]["match"], bundle[0]["prediction"])
    else:
        card = build_daily_brief_card(
            bundle,
            title_suffix=f"⚡ 赛前终审锁盘更新（已锁盘·{len(bundle)}场）",
        )
    res = send_feishu_card(card)
    if res.get("ok"):
        for item in bundle:
            mark_feishu_pushed(item["prediction"]["id"])
            mark_auto_pushed(
                f"prematch_1h_{item['match']['match_id']}",
                "PREMATCH_1H",
                f"{item['match']['home_team_cn']} vs {item['match']['away_team_cn']}",
            )
    return {"ok": res.get("ok"), "count": len(bundle), "feishu": res, "sync": sync_res}


def run_daily_review(force: bool = False) -> Dict[str, Any]:
    now_bjt = datetime.now(BJT)
    push_key = f"cloud_review_{now_bjt.strftime('%Y-%m-%d')}"
    if not force and has_auto_pushed(push_key):
        return {"ok": True, "skipped": True, "reason": "今日赛后复盘已推送"}

    sync_res = sync_quick(days_back=3, days_ahead=5)
    newly = review_finished_matches()
    if not newly:
        mark_auto_pushed(push_key, "DAILY_REVIEW", "昨日无已预测完场比赛")
        return {"ok": True, "newly_reviewed": 0, "sync": sync_res}

    all_reviews = list_reviews(limit=5000)
    summary = summarize_review_performance(all_reviews)
    res = send_feishu_card(build_review_report_card(summary, newly))
    if res.get("ok"):
        mark_auto_pushed(push_key, "DAILY_REVIEW", f"复盘 {len(newly)} 场")
    pruned = prune_redundant_predictions(keep_days=7)
    return {"ok": res.get("ok"), "newly_reviewed": len(newly), "pruned_old_drafts": pruned, "summary": summary, "feishu": res}


def run_auto() -> Dict[str, Any]:
    """根据北京时间自动分发任务（v1.9 大幅放宽容错窗口，就算 GitHub 免费队列延迟 2~3 小时也绝不漏发！）"""
    now_bjt = datetime.now(BJT)
    h = now_bjt.hour
    results: Dict[str, Any] = {"bjt_time": now_bjt.strftime("%Y-%m-%d %H:%M")}

    # 复盘窗口放宽至 07:00~15:59，晚间简报放宽至 18:00~23:59（靠 auto_push_logs 严格去重，每档只发 1 次）
    if 7 <= h <= 15:
        results["daily_review"] = run_daily_review()
    if 11 <= h <= 15:
        results["daily_noon"] = run_daily_brief("1200", "12:00 午间初判简报")
    if 18 <= h <= 23:
        results["daily_evening"] = run_daily_brief("2000", "20:00 晚间盘口更新简报")

    # 任何唤醒时段都顺带检查一次赛前约 1 小时窗口，并确保未来 48 小时赛程在手机网页上均已出预测
    results["prematch_1h"] = run_prematch_1h()
    ensure_upcoming_predicted_for_web()
    return results


def ensure_upcoming_predicted_for_web(limit: int = 120, max_per_run: int = 20) -> int:
    """
    确保未来 72 小时内的未开赛五大联赛/欧冠在手机云端网页里都有最新 v3.0 预测：
    - 缺失预测的场次优先补齐；
    - 未锁盘(is_locked=0)场次若模型版本落后于 v3.0 或盘口有最新快照，自动重刷（消灭无赔率/旧版僵尸预测）。
    """
    now_utc = datetime.now(timezone.utc)
    rows = list_matches_with_predictions(status="SCHEDULED", limit=limit)
    todo = []
    for r in rows:
        try:
            kdt = datetime.fromisoformat(r["kickoff_utc"].replace("Z", "+00:00"))
            hrs = (kdt - now_utc).total_seconds() / 3600.0
            if not (0.0 <= hrs <= 72.0):
                continue
        except Exception:
            continue
        existing = get_latest_prediction(r["match_id"])
        if existing and int(existing.get("is_locked") or 0) == 1:
            continue
        need_refresh = existing is None
        if not need_refresh and existing:
            if str(existing.get("model_version") or "") != MODEL_VERSION_LABEL:
                need_refresh = True
            else:
                odds_hist = get_odds_history(r["match_id"])
                if odds_hist:
                    last_od_ts = str(odds_hist[-1].get("captured_at") or "")
                    pred_ts = str(existing.get("created_at") or "")
                    if last_od_ts > pred_ts or existing.get("market_prob_home") is None:
                        need_refresh = True
        if need_refresh:
            todo.append((hrs, r))
    if not todo:
        return 0
    todo.sort(key=lambda t: t[0])
    batch = todo[:max_per_run]
    ENGINE_CACHE.ensure_loaded()
    for hrs, r in batch:
        predict_match(r, ai_intel_items=None, stage="PREMATCH", lock=False, fetch_live_summary=(hrs <= 18.0))
    return len(batch)


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Actions 0成本云端定时推送入口")
    parser.add_argument(
        "--task",
        default="auto",
        choices=["auto", "daily_noon", "daily_evening", "prematch_1h", "daily_review"],
    )
    parser.add_argument("--force", action="store_true", help="忽略当日去重强制推送一次（测试用）")
    args = parser.parse_args()

    init_db()
    if args.task == "daily_noon":
        out = run_daily_brief("1200", "12:00 午间初判简报", force=args.force)
    elif args.task == "daily_evening":
        out = run_daily_brief("2000", "20:00 晚间盘口更新简报", force=args.force)
    elif args.task == "prematch_1h":
        out = run_prematch_1h(force=args.force)
    elif args.task == "daily_review":
        out = run_daily_review(force=args.force)
    else:
        out = run_auto()

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
