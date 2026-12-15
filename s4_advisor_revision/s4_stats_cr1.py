"""Sprint 4 (advisor_revision_s4) 확증 통계 모듈 (G7 / G7+ 준수, 순수 Python/NumPy 무-scipy 구현).

SPRINT4_ADVISOR_SPEC.ko.md §4 규약:
- 양측 CR1 군집-강건 t(G-1) 검정 및 95% 신뢰구간
- G개 독립 군집 평균 Wilcoxon 부호순위 검정 (m<=20 무동점 정확 분포, 그 외 동점·연속성 보정 정규근사)
- 트랙별 사전 등록 Holm-Bonferroni FWER (alpha=0.05)
- Joint F1 (= Answer F1 * Support F1), Joint EM, both_awm1 매칭 부분집합 대조
- G7+ 하드 가드: G < 10 또는 G_eff < 8.0 일 때 백분위 군집 부트스트랩 산출 시 ValueError 강제 발생.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import s4_env as E

G7_MIN_CLUSTERS = 10
G7_MIN_GEFF = 8.0


# ------------------------------ 순수 수학 분포 함수 (scipy 미사용) ------------------------------
def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    """Lentz 연분수 알고리즘으로 정규화 불완전 베타 함수 I_x(a, b) 의 연분수 항 계산."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """정규화 불완전 베타 함수 I_x(a, b) (0 <= x <= 1)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """자유도 df 의 양측 Student-t p-값."""
    if df <= 0:
        return 1.0
    if math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    t2 = float(t_stat) * float(t_stat)
    x = float(df) / (float(df) + t2)
    p = regularized_incomplete_beta(0.5 * float(df), 0.5, x)
    return float(min(1.0, max(0.0, p)))


def student_t_crit(df: int, alpha: float = 0.05) -> float:
    """양측 유의수준 alpha 에 해당하는 t_{1 - alpha/2, df} 임계값 (이분법 1e-10 정밀도)."""
    if df <= 0:
        return float("nan")
    lo, hi = 0.0, 100.0
    while student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def normal_two_sided_p(z: float) -> float:
    """표준정규분포 양측 p-값."""
    return float(min(1.0, max(0.0, math.erfc(abs(float(z)) / math.sqrt(2.0)))))


# ------------------------------ 군집 통계: G, G_eff, CR1 t(G-1), Wilcoxon ------------------------------
def cluster_structure(comps: Sequence) -> Dict[str, object]:
    """군집 수 G, Kish 유효 군집 수 G_eff, 최대 군집 비중 계산."""
    comps_arr = np.asarray(comps)
    n = int(len(comps_arr))
    if n == 0:
        return {"n": 0, "G": 0, "G_eff": 0.0, "max_cluster_n": 0, "max_cluster_share": 0.0}
    uniq, counts = np.unique(comps_arr, return_counts=True)
    G = int(len(uniq))
    g_eff = float((n * n) / float(np.sum(counts.astype(np.float64) ** 2)))
    max_n = int(np.max(counts))
    return {
        "n": n,
        "G": G,
        "G_eff": g_eff,
        "max_cluster_n": max_n,
        "max_cluster_share": float(max_n / n),
    }


def cr1_cluster_t_test(a: Sequence[float], b: Sequence[float], comps: Sequence,
                       scale: float = 100.0, alpha: float = 0.05) -> Dict[str, object]:
    """양측 CR1 군집-강건 t(G-1) 검정 및 (1-alpha) 신뢰구간.

    인터셉트 단일 OLS (d_i = mu + e_i) 에 대한 표준 Liang-Zeger CR1 분산:
      Var_CR1(d_bar) = (G / (G - 1)) * sum_g (sum_{i in g} (d_i - d_bar))^2 / n^2.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    assert len(a_arr) == len(b_arr) == len(comps), "a, b, comps 길이 불일치"
    n = len(a_arr)
    cs = cluster_structure(comps)
    G = cs["G"]
    d = (a_arr - b_arr) * float(scale)
    mean_d = float(d.mean()) if n > 0 else 0.0
    mean_a = float(a_arr.mean() * scale) if n > 0 else 0.0
    mean_b = float(b_arr.mean() * scale) if n > 0 else 0.0

    if G < 2 or n == 0:
        return {
            "diff": mean_d,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "se_cr1": float("nan"),
            "t_stat": float("nan"),
            "df": max(0, G - 1),
            "p_two_sided": 1.0,
            "ci95": [float("nan"), float("nan")],
            "n": n,
            "G": G,
            "G_eff": cs["G_eff"],
            "wins": int((a_arr > b_arr + 1e-12).sum()),
            "losses": int((b_arr > a_arr + 1e-12).sum()),
            "ties": int((np.abs(a_arr - b_arr) <= 1e-12).sum()),
            "significant": False,
        }

    _, inv = np.unique(np.asarray(comps), return_inverse=True)
    resid = d - mean_d
    u_g = np.bincount(inv, weights=resid, minlength=G)
    var_cr1 = (float(G) / float(G - 1)) * float(np.sum(u_g ** 2)) / float(n * n)
    se_cr1 = math.sqrt(max(0.0, var_cr1))
    df = G - 1
    if se_cr1 <= 1e-15:
        if abs(mean_d) <= 1e-15:
            t_stat, p_val = 0.0, 1.0
        else:
            t_stat = math.copysign(float("inf"), mean_d)
            p_val = 0.0
        ci_lo, ci_hi = mean_d, mean_d
    else:
        t_stat = mean_d / se_cr1
        p_val = student_t_two_sided_p(t_stat, df)
        t_c = student_t_crit(df, alpha=alpha)
        ci_lo = mean_d - t_c * se_cr1
        ci_hi = mean_d + t_c * se_cr1

    return {
        "diff": mean_d,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "se_cr1": float(se_cr1),
        "t_stat": float(t_stat),
        "df": int(df),
        "p_two_sided": float(p_val),
        "ci95": [float(ci_lo), float(ci_hi)],
        "n": int(n),
        "G": int(G),
        "G_eff": float(cs["G_eff"]),
        "wins": int((a_arr > b_arr + 1e-12).sum()),
        "losses": int((b_arr > a_arr + 1e-12).sum()),
        "ties": int((np.abs(a_arr - b_arr) <= 1e-12).sum()),
        "significant": bool(p_val < alpha),
        "superior": bool(mean_d > 0.0 and ci_lo > 0.0 and p_val < alpha),
        "inferior": bool(mean_d < 0.0 and ci_hi < 0.0 and p_val < alpha),
    }


def _exact_wilcoxon_two_sided_p(w_stat: int, m: int) -> float:
    """동점 없는 m<=20 표본의 정확 양측 Wilcoxon 부호순위 p-값 (동적 계획법)."""
    max_s = m * (m + 1) // 2
    dp = [0] * (max_s + 1)
    dp[0] = 1
    for r in range(1, m + 1):
        for s in range(max_s, r - 1, -1):
            dp[s] += dp[s - r]
    tail = sum(dp[: int(w_stat) + 1])
    total = 1 << m
    return float(min(1.0, 2.0 * tail / float(total)))


def cluster_wilcoxon_test(a: Sequence[float], b: Sequence[float], comps: Sequence,
                          alpha: float = 0.05) -> Dict[str, object]:
    """G개 독립 군집 평균 차이에 대한 양측 Wilcoxon 부호순위 검정."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    assert len(a_arr) == len(b_arr) == len(comps)
    uniq, inv = np.unique(np.asarray(comps), return_inverse=True)
    G = int(len(uniq))
    cnt = np.bincount(inv, minlength=G).astype(np.float64)
    cl_diff = np.bincount(inv, weights=(a_arr - b_arr), minlength=G) / np.maximum(1.0, cnt)

    nz_mask = np.abs(cl_diff) > 1e-12
    nz = cl_diff[nz_mask]
    m = int(len(nz))
    cl_pos = int((nz > 0).sum())
    cl_neg = int((nz < 0).sum())
    cl_tie = int(G - m)

    if m == 0:
        return {
            "G": G, "m_nonzero": 0, "cluster_wins": 0, "cluster_losses": 0, "cluster_ties": cl_tie,
            "w_plus": 0.0, "w_minus": 0.0, "w_stat": 0.0, "p_two_sided": 1.0,
            "method": "degenerate_all_zero", "significant": False,
        }

    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    sorted_abs = abs_nz[order]
    ranks = np.zeros(m, dtype=np.float64)
    tie_sizes = []
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(sorted_abs[j + 1] - sorted_abs[i]) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        if j > i:
            tie_sizes.append(j - i + 1)
        i = j + 1

    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    w_stat = min(w_plus, w_minus)

    if m <= 20 and not tie_sizes:
        p_val = _exact_wilcoxon_two_sided_p(int(round(w_stat)), m)
        method = "exact"
    else:
        mu = m * (m + 1) / 4.0
        tie_corr = sum(t * (t * t - 1) for t in tie_sizes) / 48.0
        var = m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr
        if var <= 1e-15:
            p_val = 1.0
        else:
            diff_cc = max(0.0, abs(w_plus - mu) - 0.5)
            z = diff_cc / math.sqrt(var)
            p_val = normal_two_sided_p(z)
        method = "normal_approx_tie_cc"

    return {
        "G": G,
        "m_nonzero": m,
        "cluster_wins": cl_pos,
        "cluster_losses": cl_neg,
        "cluster_ties": cl_tie,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "w_stat": w_stat,
        "p_two_sided": float(p_val),
        "method": method,
        "significant": bool(p_val < alpha),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> List[Dict[str, object]]:
    """사전 등록 가설 가족에 대한 Holm-Bonferroni 순차 FWER 보정."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, max(prev, float(p_values[i]) * (m - rank)))
        adj[i] = val
        prev = val
    return [
        {"idx": i, "p_raw": float(p_values[i]), "p_adj": float(adj[i]), "rejected": bool(adj[i] < alpha)}
        for i in range(m)
    ]


def exact_sign_test(wins: int, losses: int) -> float:
    """이항 정확 양측 부호 검정(McNemar 정확 검정과 동치)."""
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    # log-sum-exp 없이 math.comb 사용 (Python 3.12 임의 정밀도 정수)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * tail / float(1 << n)))


# ------------------------------ G7+ 강제 차단 군집 부트스트랩 ------------------------------
def guarded_cluster_bootstrap_diff(a: Sequence[float], b: Sequence[float], comps: Sequence,
                                   n_boot: int = 10000, seed: int = E.SEED,
                                   scale: float = 100.0) -> Dict[str, object]:
    """G7+ 가드 적용 백분위 군집 부트스트랩.

    G < 10 또는 G_eff < 8.0 이면 백분위 부트스트랩 왜곡 방지를 위해 ValueError 를 강제 발생시킨다.
    """
    cs = cluster_structure(comps)
    if cs["G"] < G7_MIN_CLUSTERS or cs["G_eff"] < G7_MIN_GEFF:
        raise ValueError(
            "G7+ 차단: 백분위 군집 부트스트랩 금지 조건 위반 "
            "(G=%d < %d 또는 G_eff=%.2f < %.1f). CR1 t(G-1) / Wilcoxon / 정확 부호 검정을 사용하라."
            % (cs["G"], G7_MIN_CLUSTERS, cs["G_eff"], G7_MIN_GEFF)
        )

    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    uniq, inv = np.unique(np.asarray(comps), return_inverse=True)
    G = len(uniq)
    sa = np.bincount(inv, weights=a_arr, minlength=G)
    sb = np.bincount(inv, weights=b_arr, minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rs = np.random.RandomState(int(seed))
    idx = rs.randint(0, G, size=(int(n_boot), G))
    d = (sa[idx] - sb[idx]).sum(1) / cnt[idx].sum(1) * float(scale)
    pt = float((a_arr - b_arr).mean() * float(scale))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {
        "diff": pt,
        "ci95": [float(lo), float(hi)],
        "p_boot_one_sided": float((d <= 0.0).mean()),
        "p_boot_two_sided": float(min(1.0, 2.0 * min((d <= 0.0).mean(), (d >= 0.0).mean()))),
        "n": int(len(a_arr)),
        "G": int(G),
        "G_eff": float(cs["G_eff"]),
        "n_boot": int(n_boot),
    }


def paired_significance_report(a: Sequence[float], b: Sequence[float], comps: Sequence,
                               alpha: float = 0.05, include_bootstrap_if_valid: bool = True,
                               n_boot: int = 10000, seed: int = E.SEED) -> Dict[str, object]:
    """G7+ 표준 3중 합치 통계 보고 (CR1 t(G-1) + Cluster Wilcoxon + Sign/McNemar + 조건부 Bootstrap)."""
    cr1 = cr1_cluster_t_test(a, b, comps, scale=100.0, alpha=alpha)
    wil = cluster_wilcoxon_test(a, b, comps, alpha=alpha)
    p_sign = exact_sign_test(cr1["wins"], cr1["losses"])
    cs = cluster_structure(comps)
    boot_allowed = (cs["G"] >= G7_MIN_CLUSTERS and cs["G_eff"] >= G7_MIN_GEFF)
    boot = (
        guarded_cluster_bootstrap_diff(a, b, comps, n_boot=n_boot, seed=seed)
        if (include_bootstrap_if_valid and boot_allowed)
        else None
    )
    return {
        "n": cs["n"],
        "G": cs["G"],
        "G_eff": cs["G_eff"],
        "cr1_t": cr1,
        "cluster_wilcoxon": wil,
        "exact_sign_p": p_sign,
        "bootstrap_allowed_g7": boot_allowed,
        "bootstrap": boot,
        "concordant_significant": bool(cr1["significant"] and wil["significant"]),
    }


# ------------------------------ Joint F1/EM 및 both_awm1 매칭 산출 ------------------------------
def compute_joint_metrics(em: float, f1: float, sup_em: float, sup_f1: float) -> Dict[str, float]:
    """2Wiki 4h 등 이지선다 우연 정답 통제용 Joint EM & Joint F1 (Answer x Support)."""
    joint_em = 1.0 if (float(em) >= 1.0 and float(sup_em) >= 1.0) else 0.0
    joint_f1 = float(f1) * float(sup_f1)
    return {"joint_em": float(joint_em), "joint_f1": float(joint_f1)}


def ensure_joint_fields(rec: Dict) -> Dict:
    """레코드에 joint_f1 / joint_em 필드를 보장(원본 변경 없이 사본 반환)."""
    r = dict(rec)
    jm = compute_joint_metrics(
        r.get("em", 0.0), r.get("f1", 0.0), r.get("sup_em", 0.0), r.get("sup_f1", 0.0)
    )
    r["joint_em"] = jm["joint_em"]
    r["joint_f1"] = jm["joint_f1"]
    return r


def matched_both_awm1_report(recs_a: Sequence[Dict], recs_b: Sequence[Dict],
                             metrics: Sequence[str] = ("f1", "em", "sup_f1", "joint_f1"),
                             alpha: float = 0.05) -> Dict[str, object]:
    """두 조건 모두 active_wm_complete >= 1.0 인 매칭 교집합(both_awm1)에서의 순수 독해력 비교."""
    ma = {r["qid"]: ensure_joint_fields(r) for r in recs_a}
    mb = {r["qid"]: ensure_joint_fields(r) for r in recs_b}
    common_qids = [
        qid for qid in ma
        if qid in mb
        and float(ma[qid].get("active_wm_complete", 0.0)) >= 1.0
        and float(mb[qid].get("active_wm_complete", 0.0)) >= 1.0
    ]
    comps = [ma[qid]["comp"] for qid in common_qids]
    cs = cluster_structure(comps)
    out = {"n_both_awm1": len(common_qids), "cluster_info": cs, "metrics": {}}
    if not common_qids:
        return out
    for m in metrics:
        va = [float(ma[qid].get(m, 0.0)) for qid in common_qids]
        vb = [float(mb[qid].get(m, 0.0)) for qid in common_qids]
        out["metrics"][m] = paired_significance_report(
            va, vb, comps, alpha=alpha, include_bootstrap_if_valid=False
        )
    return out


def holm_family_compare(pair_reports: Dict[str, Dict], p_key: str = "cr1_t",
                        alpha: float = 0.05) -> Dict[str, Dict]:
    """사전 등록 쌍별 비교 딕셔너리에 Holm-Bonferroni FWER 보정 적용."""
    names = list(pair_reports.keys())
    p_raws = [float(pair_reports[k][p_key]["p_two_sided"]) for k in names]
    adj = holm_bonferroni(p_raws, alpha=alpha)
    out = {}
    for name, a in zip(names, adj):
        out[name] = {
            "p_raw": a["p_raw"],
            "p_adj": a["p_adj"],
            "rejected": a["rejected"],
            "diff_pp": float(pair_reports[name]["cr1_t"]["diff"]),
            "ci95": pair_reports[name]["cr1_t"]["ci95"],
            "p_wilcoxon": float(pair_reports[name]["cluster_wilcoxon"]["p_two_sided"]),
        }
    return out
