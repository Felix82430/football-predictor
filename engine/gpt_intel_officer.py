"""
足球双线受控 GPT 只读情报风控官（严守 14 天公证期封冻红线！）
- 绝不改动 Dixon-Coles 任何预测概率、预期进球、把握度分或配串逻辑；
- 仅产出只读风控摘要（headline / risk_level / watch_points / cold_water）缓存至 data/gpt_intel_cache.json 供网页单场详情展示；
- 双线智能路由：
  - ☁️ 云端 GitHub Actions：GitHub Models 官方免费 openai/gpt-4o-mini（0 成本，不碰个人主号）；
  - 💻 本机 Windows：官方 OpenAI codex.cmd exec -s read-only（复用已登录的 GPT 会员）；
  - 异常静默降级，永不影响主流程。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from config import CACHE_DIR, DATA_DIR

GPT_CACHE_PATH = DATA_DIR / "gpt_intel_cache.json"
CACHE_TTL_HOURS = 6.0


def load_gpt_intel_cache() -> Dict[str, Dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not GPT_CACHE_PATH.exists():
        return {}
    try:
        d = json.loads(GPT_CACHE_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_gpt_intel_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    items = sorted(cache.items(), key=lambda kv: str((kv[1] or {}).get("updated_at") or ""), reverse=True)[:120]
    GPT_CACHE_PATH.write_text(json.dumps(dict(items), ensure_ascii=False, indent=2), encoding="utf-8")


def _is_fresh(entry: Optional[Dict[str, Any]]) -> bool:
    if not entry or not entry.get("updated_at"):
        return False
    try:
        dt = datetime.fromisoformat(str(entry["updated_at"]).replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - dt).total_seconds() < CACHE_TTL_HOURS * 3600
    except Exception:
        return False


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _call_openai_compat(prompt: str, base_url: str, api_key: str, model: str) -> Optional[str]:
    try:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if "models.github.ai" in base_url:
            headers["Accept"] = "application/vnd.github+json"
            headers["X-GitHub-Api-Version"] = "2022-11-28"
        with httpx.Client(timeout=40.0, follow_redirects=True) as cli:
            r = cli.post(
                base_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "你是冷静克制的足球量化风控官，只输出严格合法 JSON，绝不输出多余文字。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 1400,
                },
            )
            if r.status_code != 200 or "json" not in (r.headers.get("content-type") or "").lower():
                return None
            data = r.json()
            return (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    except Exception:
        return None


def _find_codex_bin() -> Optional[str]:
    for cand in ("codex.cmd", "codex"):
        found = shutil.which(cand)
        if found and not found.lower().endswith(".ps1"):
            return found
    npm_cmd = Path(os.environ.get("APPDATA", "")) / "npm" / "codex.cmd"
    if npm_cmd.exists():
        return str(npm_cmd)
    return None


def _call_local_codex(prompt: str) -> Optional[str]:
    codex_bin = _find_codex_bin()
    if not codex_bin:
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="codex_fb_", suffix=".txt", dir=str(CACHE_DIR))
    os.close(fd)
    try:
        full_prompt = (
            "不要调用任何工具、不要读取文件、不要执行命令。直接根据下面提供的赛事事实，"
            "仅输出一段合法 JSON 对象（不要 markdown 说明）：\n\n" + prompt
        )
        proc = subprocess.run(
            [codex_bin, "exec", "-s", "read-only", "--skip-git-repo-check", "-o", tmp_path, "-"],
            input=full_prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=90,
        )
        if Path(tmp_path).exists():
            txt = Path(tmp_path).read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return txt
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def _invoke_gpt(prompt: str) -> tuple[Optional[str], str]:
    oa_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if oa_key:
        base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1/chat/completions").strip()
        model = (os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()
        res = _call_openai_compat(prompt, base, oa_key, model)
        if res:
            return res, f"OpenAI API ({model})"

    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_TOKEN"):
        res = _call_openai_compat(
            prompt,
            "https://models.github.ai/inference/chat/completions",
            os.environ["GITHUB_TOKEN"].strip(),
            "openai/gpt-4o-mini",
        )
        if res:
            return res, "GitHub Models (GPT-4o-mini 免费云端)"

    res = _call_local_codex(prompt)
    if res:
        return res, "OpenAI Codex (本机 GPT 会员)"

    return None, ""


def refresh_football_gpt_intel(matches_out: List[Dict[str, Any]], max_matches: int = 8, force: bool = False) -> Dict[str, Any]:
    """只读审阅未来 48 小时内即将开赛的足球焦点战，严禁改动任何模型概率或参数！"""
    cache = load_gpt_intel_cache()
    now_utc = datetime.now(timezone.utc)
    need: List[Dict[str, Any]] = []

    for m in matches_out:
        if m.get("status") != "SCHEDULED" or not m.get("prediction"):
            continue
        try:
            kdt = datetime.fromisoformat(str(m["kickoff_utc"]).replace("Z", "+00:00"))
            hrs = (kdt - now_utc).total_seconds() / 3600.0
            if not (0.0 <= hrs <= 48.0):
                continue
        except Exception:
            continue
        mid = m["match_id"]
        if (not force) and _is_fresh(cache.get(mid)):
            continue
        need.append(m)

    if not need:
        return cache

    need.sort(key=lambda x: ((x.get("prediction") or {}).get("confidence") or {}).get("score", 0), reverse=True)
    batch = need[:max_matches]
    briefs = []
    for m in batch:
        p = m["prediction"]
        c = p.get("confidence") or {}
        fat = p.get("fatigue") or {}
        ni = p.get("news_injuries") or {}
        oh = m.get("odds_history") or []
        od = oh[-1] if oh else {}
        briefs.append(
            {
                "match_id": m["match_id"],
                "league": m["league_name"],
                "match": f"{m['home_team_cn']} vs {m['away_team_cn']}",
                "kickoff_bjt": m["kickoff_bjt"],
                "probs": f"主{p['final_prob_home']*100:.1f}% 平{p['final_prob_draw']*100:.1f}% 客{p['final_prob_away']*100:.1f}%",
                "xg": f"{p['final_home_xg']:.2f}:{p['final_away_xg']:.2f}",
                "rec": p["recommended_outcome"],
                "odds": f"主{od.get('home_odds')} 平{od.get('draw_odds')} 客{od.get('away_odds')}",
                "confidence": f"{c.get('score',0)}分 {p.get('traffic_light')}",
                "fatigue": fat.get("summary", ""),
                "injuries_cnt": len(ni.get("injuries") or []),
                "traffic_note": p.get("traffic_note", ""),
                "odds_trend": p.get("odds_trend_note", ""),
            }
        )

    prompt = (
        "请你以【冷静挑刺的足球量化风控合伙人】身份，审阅以下即将开赛的五大联赛/欧冠量化预测摘要。"
        "你只做【只读风控与暗雷提示】，不要覆盖模型概率，也不要给出“不输/双选”和稀泥建议。\n"
        "严格输出一个 JSON 对象，Key 必须是每场的 match_id，Value 格式固定为：\n"
        '{"headline":"不超过24字的一针见血风控定性","risk_level":"LOW或MEDIUM或HIGH",'
        '"watch_points":["看点1(结合体能/盘口/进球节奏)","看点2"],"cold_water":"一句话泼冷水：指出最可能翻车的隐患"}\n\n'
        "待审场次：\n" + json.dumps(briefs, ensure_ascii=False)
    )

    raw, provider = _invoke_gpt(prompt)
    parsed = _extract_json_obj(raw or "")
    if parsed:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for m in batch:
            mid = m["match_id"]
            item = parsed.get(mid)
            if isinstance(item, dict) and item.get("headline"):
                rl = str(item.get("risk_level") or "MEDIUM").upper()
                if rl not in ("LOW", "MEDIUM", "HIGH"):
                    rl = "MEDIUM"
                cache[mid] = {
                    "headline": str(item.get("headline"))[:60],
                    "risk_level": rl,
                    "watch_points": [str(x)[:90] for x in (item.get("watch_points") or [])[:3]],
                    "cold_water": str(item.get("cold_water") or "")[:120],
                    "provider": provider,
                    "updated_at": ts,
                }
        save_gpt_intel_cache(cache)
    return cache
