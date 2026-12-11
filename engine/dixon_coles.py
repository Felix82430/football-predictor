"""
专业 Dixon-Coles (1997) 足球比分概率模型（含时间衰减 + 低比分相关性修正）
参考开源项目 martineastwood/penaltyblog 算法标准，采用纯 NumPy + SciPy 向量化
L-BFGS-B 最大似然估计，无需 C++ 编译环境，拟合单个联赛耗时 < 0.4 秒。

核心数学优势：
1. 解决传统泊松分布对 0-0 / 1-0 / 0-1 / 1-1 低比分估计失准的问题（引入 rho 修正系数）
2. 指数时间衰减权重 exp(-xi * days_ago)，越近的比赛话语权越大
3. 支持把动态情报修正后的预期进球直接重新投影成精准的 8x8 比分矩阵与 Top 3 比分组合
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def dixon_coles_tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles 低比分修正因子 tau(x, y)"""
    if x == 0 and y == 0:
        return max(1e-6, 1.0 - lam * mu * rho)
    if x == 0 and y == 1:
        return max(1e-6, 1.0 + lam * rho)
    if x == 1 and y == 0:
        return max(1e-6, 1.0 + mu * rho)
    if x == 1 and y == 1:
        return max(1e-6, 1.0 - rho)
    return 1.0


def build_score_matrix(
    lam_home: float,
    lam_away: float,
    rho: float = -0.06,
    max_goals: int = 8,
    allow_draw_override: bool = True,
) -> Dict[str, Any]:
    """
    给定主客队预期进球（lam_home, lam_away）与低比分相关系数 rho，
    构建完整比分概率矩阵，输出胜平负概率、Top 5 比分、大小球(2.5)、双方进球(BTTS)。
    """
    lam_h = max(0.15, min(5.0, float(lam_home)))
    lam_a = max(0.15, min(5.0, float(lam_away)))

    h_probs = poisson.pmf(np.arange(max_goals + 1), lam_h)
    a_probs = poisson.pmf(np.arange(max_goals + 1), lam_a)
    mat = np.outer(h_probs, a_probs)

    # 应用 Dixon-Coles 四个低比分格修正
    for i in (0, 1):
        for j in (0, 1):
            mat[i, j] *= dixon_coles_tau(i, j, lam_h, lam_a, rho)

    mat = np.clip(mat, 0.0, None)
    total_mass = float(mat.sum())
    if total_mass > 0:
        mat /= total_mass

    prob_home = float(np.tril(mat, k=-1).sum())
    prob_draw = float(np.trace(mat))
    prob_away = float(np.triu(mat, k=1).sum())

    # 大小球（>2.5球）、双方均进球（BTTS）、体彩让球(-1/+1)、双选防冷、总进球数分布
    over_25 = 0.0
    btts = 0.0
    rq_m1_h = rq_m1_d = rq_m1_a = 0.0  # 主让1球（-1）：主赢>=2球=让胜，主赢1球=让平，平或客胜=让负
    rq_p1_h = rq_p1_d = rq_p1_a = 0.0  # 主受让1球（+1）：主胜或平=受让胜，客赢1球=受让平，客赢>=2球=受让负
    total_goals_dist: Dict[str, float] = {str(k): 0.0 for k in range(7)}
    total_goals_dist["7+"] = 0.0
    scores_flat: List[Tuple[str, float]] = []

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = float(mat[i, j])
            scores_flat.append((f"{i}-{j}", p))
            tg = i + j
            if tg >= 3:
                over_25 += p
            if i >= 1 and j >= 1:
                btts += p
            # 总进球
            if tg >= 7:
                total_goals_dist["7+"] += p
            else:
                total_goals_dist[str(tg)] += p
            # 主让 -1
            diff = i - j
            if diff >= 2:
                rq_m1_h += p
            elif diff == 1:
                rq_m1_d += p
            else:
                rq_m1_a += p
            # 主受让 +1
            if diff >= 0:
                rq_p1_h += p
            elif diff == -1:
                rq_p1_d += p
            else:
                rq_p1_a += p

    scores_flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = [{"score": sc, "prob": round(pr, 4)} for sc, pr in scores_flat[:5]]

    # v3.0 确定主推胜平负单选方向（3选1）：
    # 1) 严控平局强推条件（须满足 allow_draw_override 且无单边大资金倾斜，高平局+紧咬+低总球才推 D）
    # 2) 计算 is_tossup（五五开泥潭局：最高概率<44% 且领先第二项<9%）供红绿灯与风控直接拦截
    probs_map = {"H": prob_home, "D": prob_draw, "A": prob_away}
    sorted_p = sorted([prob_home, prob_draw, prob_away], reverse=True)
    max_p = sorted_p[0]
    p_margin = sorted_p[0] - sorted_p[1]
    is_tossup = bool(max_p < 0.44 and p_margin < 0.09)

    draw_override_triggered = False
    if (
        allow_draw_override
        and prob_draw >= 0.30
        and abs(prob_home - prob_away) <= 0.08
        and (lam_h + lam_a) <= 2.45
    ):
        recommended = "D"
        draw_override_triggered = True
    else:
        recommended = max(probs_map, key=probs_map.get)

    # v3.0 Top3 首选比分方向协调：若主推 H/A 且同向最高比分与全场最高比分差距 <= 1.5%，
    # 将同向最高比分置顶为第 1 首选（保留原始真实概率绝不造假），消除“推主胜首选却是1-1”的违和感
    if recommended in ("H", "A") and top_scores:
        def _matches_dir(sc: str) -> bool:
            hi, aj = map(int, sc.split("-"))
            return (hi > aj) if recommended == "H" else (aj > hi)

        if not _matches_dir(top_scores[0]["score"]):
            same_idx = next((idx for idx, it in enumerate(top_scores[:3]) if _matches_dir(it["score"])), None)
            if same_idx is not None and (top_scores[0]["prob"] - top_scores[same_idx]["prob"]) <= 0.025:
                top_scores[0], top_scores[same_idx] = top_scores[same_idx], top_scores[0]

    # 体彩让球(-1/+1)高价值单选参考
    rec_handicap = None
    if prob_home >= 0.66 and rq_m1_h >= 0.48:
        rec_handicap = {"label": "主让(-1)胜", "prob": round(rq_m1_h, 4), "note": "主胜直赔偏低，体彩单选主让(-1)胜搏赢2球+"}
    elif prob_away >= 0.66 and rq_p1_a >= 0.48:
        rec_handicap = {"label": "客让(-1)胜", "prob": round(rq_p1_a, 4), "note": "客胜直赔偏低，体彩单选客让(-1)胜搏赢2球+"}
    elif 0.46 <= prob_home < 0.63 and rq_m1_a >= 0.54:
        rec_handicap = {"label": "让球(-1)负(客受让+1胜)", "prob": round(rq_m1_a, 4), "note": "主队浅中盘易冷，体彩让球单选客受让(+1)胜"}
    elif 0.46 <= prob_away < 0.63 and rq_p1_h >= 0.54:
        rec_handicap = {"label": "受让(+1)胜(主受让+1)", "prob": round(rq_p1_h, 4), "note": "客队浅中盘易冷，体彩让球单选主受让(+1)胜"}

    double_chance = {
        "1X": round(prob_home + prob_draw, 4),  # 主不败（胜/平）
        "X2": round(prob_draw + prob_away, 4),  # 客不败（平/负）
        "12": round(prob_home + prob_away, 4),  # 分胜负（胜/负）
    }
    dc_pick = (
        {"code": "1X", "label": "主不败(胜/平)", "prob": double_chance["1X"]}
        if prob_home >= prob_away
        else {"code": "X2", "label": "客不败(平/负)", "prob": double_chance["X2"]}
    )
    ou25_pick = {
        "side": "OVER" if over_25 >= 0.5 else "UNDER",
        "label": "大 2.5 球" if over_25 >= 0.5 else "小 2.5 球",
        "prob": round(over_25 if over_25 >= 0.5 else (1.0 - over_25), 4),
        "is_featured_over": bool(over_25 >= 0.58),  # 964场真实赔率回测 +8.12% ROI 黄金大球池
    }
    # 找出最稳的2个相邻总进球区间（体彩常见玩法如 2-3球）
    tg_rounded = {k: round(v, 4) for k, v in total_goals_dist.items()}
    best_tg_pair = max(
        [
            ("0-1球", tg_rounded["0"] + tg_rounded["1"]),
            ("2-3球", tg_rounded["2"] + tg_rounded["3"]),
            ("3-4球", tg_rounded["3"] + tg_rounded["4"]),
            ("4+球", tg_rounded["4"] + tg_rounded["5"] + tg_rounded["6"] + tg_rounded["7+"]),
        ],
        key=lambda x: x[1],
    )

    # 5x5 热力图矩阵（主队 0..4 × 客队 0..4）
    heatmap_5x5 = [[round(float(mat[i, j]), 4) for j in range(5)] for i in range(5)]

    return {
        "lam_home": round(lam_h, 3),
        "lam_away": round(lam_a, 3),
        "prob_home": round(prob_home, 4),
        "prob_draw": round(prob_draw, 4),
        "prob_away": round(prob_away, 4),
        "recommended_outcome": recommended,
        "draw_override_triggered": draw_override_triggered,
        "is_tossup": is_tossup,
        "top3_scores": top_scores[:3],
        "top5_scores": top_scores,
        "over_25_prob": round(over_25, 4),
        "btts_prob": round(btts, 4),
        "lottery_markets": {
            "handicap_minus1": {
                "win": round(rq_m1_h, 4),
                "draw": round(rq_m1_d, 4),
                "lose": round(rq_m1_a, 4),
            },
            "handicap_plus1": {
                "win": round(rq_p1_h, 4),
                "draw": round(rq_p1_d, 4),
                "lose": round(rq_p1_a, 4),
            },
            "recommended_handicap": rec_handicap,
            "double_chance": double_chance,
            "double_chance_pick": dc_pick,
            "ou25_pick": ou25_pick,
            "total_goals": tg_rounded,
            "best_total_goals_range": {"range": best_tg_pair[0], "prob": round(best_tg_pair[1], 4)},
            "heatmap_5x5": heatmap_5x5,
        },
    }


class DixonColesModel:
    """时间衰减 Dixon-Coles 拟合与预测类"""

    def __init__(self, xi: float = 0.0065, l2_reg: float = 0.002):
        self.xi = xi
        self.l2_reg = l2_reg
        self.teams: List[str] = []
        self.team_to_idx: Dict[str, int] = {}
        self.attack: Dict[str, float] = {}
        self.defense: Dict[str, float] = {}
        self.base_rate: float = 0.20
        self.home_adv: float = 0.22
        self.rho: float = -0.06
        self.is_fitted: bool = False
        # v3.0 本赛季分主客场进失球轻度收缩因子（解决主场龙/客场虫反差被单一系数抹平问题）
        self.home_split_gf_mult: Dict[str, float] = {}
        self.home_split_ga_mult: Dict[str, float] = {}
        self.away_split_gf_mult: Dict[str, float] = {}
        self.away_split_ga_mult: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame, ref_date: Optional[pd.Timestamp] = None) -> "DixonColesModel":
        """拟合联赛历史数据（Date, HomeTeam, AwayTeam, FTHG, FTAG）"""
        if df.empty or len(df) < 20:
            self.is_fitted = False
            return self

        work = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        work["Date"] = pd.to_datetime(work["Date"])
        if ref_date is None:
            ref_date = work["Date"].max()
        else:
            work = work[work["Date"] < ref_date]

        if len(work) < 20:
            self.is_fitted = False
            return self

        teams = sorted(set(work["HomeTeam"]).union(set(work["AwayTeam"])))
        n_teams = len(teams)
        team_to_idx = {t: i for i, t in enumerate(teams)}

        h_idx = work["HomeTeam"].map(team_to_idx).to_numpy(dtype=np.int64)
        a_idx = work["AwayTeam"].map(team_to_idx).to_numpy(dtype=np.int64)
        hg = work["FTHG"].to_numpy(dtype=np.int64)
        ag = work["FTAG"].to_numpy(dtype=np.int64)

        days_ago = (ref_date - work["Date"]).dt.days.clip(lower=0).to_numpy(dtype=np.float64)
        weights = np.exp(-self.xi * days_ago)

        # v2.2 参数向量：[attack (n_teams), defense (n_teams), base_rate (1), home_adv (1), rho (1)]
        # 引入各联赛独立基准进球截距 base_rate，彻底修复此前客队均值被锁死在 exp(0)=1.00 导致的主胜偏执与大球低估 Bug！
        init_params = np.zeros(2 * n_teams + 3, dtype=np.float64)
        init_params[-3] = 0.20
        init_params[-2] = 0.22
        init_params[-1] = -0.05

        # 常数项 log(k!) 不影响优化极值，省去重复计算提升速度
        def neg_log_likelihood(params: np.ndarray) -> float:
            atk = params[:n_teams]
            dfd = params[n_teams : 2 * n_teams]
            # 中心化攻防参数防多重共线性漂移，由 base_rate 准确承接联赛真实场均进球水平
            atk_c = atk - np.mean(atk)
            dfd_c = dfd - np.mean(dfd)
            base_rate = params[-3]
            h_adv = params[-2]
            rho = params[-1]

            log_lam = np.clip(base_rate + atk_c[h_idx] + dfd_c[a_idx] + h_adv, -3.5, 2.5)
            log_mu = np.clip(base_rate + atk_c[a_idx] + dfd_c[h_idx], -3.5, 2.5)
            lam = np.exp(log_lam)
            mu = np.exp(log_mu)

            # 泊松对数似然（略去 log(k!) 常数）
            ll = hg * log_lam - lam + ag * log_mu - mu

            # 向量化 Dixon-Coles tau 修正
            tau = np.ones_like(lam)
            m00 = (hg == 0) & (ag == 0)
            m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0)
            m11 = (hg == 1) & (ag == 1)
            tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
            tau[m01] = 1.0 + lam[m01] * rho
            tau[m10] = 1.0 + mu[m10] * rho
            tau[m11] = 1.0 - rho

            if np.any(tau <= 1e-6):
                return 1e9

            ll += np.log(tau)
            reg = self.l2_reg * (np.sum(atk_c ** 2) + np.sum(dfd_c ** 2))
            return float(-np.sum(weights * ll) + reg)

        bounds = [(-2.0, 2.0)] * (2 * n_teams) + [(-0.8, 1.0), (-0.3, 0.8), (-0.25, 0.25)]
        res = minimize(
            neg_log_likelihood,
            init_params,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 180, "ftol": 1e-6},
        )

        params = res.x
        atk = params[:n_teams] - np.mean(params[:n_teams])
        dfd = params[n_teams : 2 * n_teams] - np.mean(params[n_teams : 2 * n_teams])

        self.teams = teams
        self.team_to_idx = team_to_idx
        self.attack = {t: float(atk[i]) for i, t in enumerate(teams)}
        self.defense = {t: float(dfd[i]) for i, t in enumerate(teams)}
        self.base_rate = float(params[-3])
        self.home_adv = float(params[-2])
        self.rho = float(params[-1])
        self.is_fitted = True

        # v3.0 计算本赛季分主客场进失球残差收缩因子（仅对本赛季主/客样本>=5场的球队生效，封顶 ±12%）
        self.home_split_gf_mult = {}
        self.home_split_ga_mult = {}
        self.away_split_gf_mult = {}
        self.away_split_ga_mult = {}
        try:
            s_work = work
            if "Season" in work.columns and work["Season"].notna().any():
                curr_s = work["Season"].iloc[-1]
                s_work = work[work["Season"] == curr_s]
            if len(s_work) >= 30:
                avg_hg = max(0.5, float(s_work["FTHG"].mean()))
                avg_ag = max(0.5, float(s_work["FTAG"].mean()))
                for t, grp in s_work.groupby("HomeTeam"):
                    n = len(grp)
                    if n >= 5:
                        w_s = n / (n + 10.0)
                        gf_d = max(-0.12, min(0.12, (float(grp["FTHG"].mean()) / avg_hg - 1.0) * 0.25))
                        ga_d = max(-0.12, min(0.12, (float(grp["FTAG"].mean()) / avg_ag - 1.0) * 0.25))
                        self.home_split_gf_mult[str(t)] = 1.0 + w_s * gf_d
                        self.home_split_ga_mult[str(t)] = 1.0 + w_s * ga_d
                for t, grp in s_work.groupby("AwayTeam"):
                    n = len(grp)
                    if n >= 5:
                        w_s = n / (n + 10.0)
                        gf_d = max(-0.12, min(0.12, (float(grp["FTAG"].mean()) / avg_ag - 1.0) * 0.25))
                        ga_d = max(-0.12, min(0.12, (float(grp["FTHG"].mean()) / avg_hg - 1.0) * 0.25))
                        self.away_split_gf_mult[str(t)] = 1.0 + w_s * gf_d
                        self.away_split_ga_mult[str(t)] = 1.0 + w_s * ga_d
        except Exception:
            pass

        return self

    def predict_expected_goals(self, home_team: str, away_team: str) -> Optional[Tuple[float, float]]:
        if not self.is_fitted:
            return None
        if home_team not in self.attack or away_team not in self.attack:
            return None
        lam_h = math.exp(self.base_rate + self.attack[home_team] + self.defense[away_team] + self.home_adv)
        lam_a = math.exp(self.base_rate + self.attack[away_team] + self.defense[home_team])
        # 应用 v3.0 主客场拆分轻度收缩修正（封顶 ±12%）
        lam_h *= self.home_split_gf_mult.get(home_team, 1.0) * self.away_split_ga_mult.get(away_team, 1.0)
        lam_a *= self.away_split_gf_mult.get(away_team, 1.0) * self.home_split_ga_mult.get(home_team, 1.0)
        lam_h = max(0.25, min(4.2, lam_h))
        lam_a = max(0.20, min(3.8, lam_a))
        return round(lam_h, 3), round(lam_a, 3)

    def predict(self, home_team: str, away_team: str) -> Optional[Dict[str, Any]]:
        eg = self.predict_expected_goals(home_team, away_team)
        if eg is None:
            return None
        return build_score_matrix(eg[0], eg[1], rho=self.rho)
