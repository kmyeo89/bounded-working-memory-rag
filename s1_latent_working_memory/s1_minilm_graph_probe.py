"""MiniLM-MDR + 희소 제목·개체 그래프 보너스(soft) 결합 진단 (opus-peer #57 제안, coordinator #77/#79).

- 읽기 전용 자산: results/s1/heads/minilm_best.pt, splits/, features/graph_*.npz, S1 clean 결과(미수정)
- probe_dev 에서 λ ∈ {0.5,1,2,4} 중 1M·2K·3+4홉 체인 완결률 최대 λ* 를 잠금(동률이면 작은 λ) 한 뒤
  holdout_eval 에서 32K/256K/1M, 1K/2K 로 none vs soft(λ*) 를 단 1회 측정한다 (holdout 은 λ 선택에 쓰지 않음).
- 출력: results/s1_minilm_graph_probe/MINILM_GRAPH_PROBE.json (+ per-question)
실행: python s1_minilm_graph_probe.py
"""
import json
import os
import time

import numpy as np
import torch

import env_setup as E
import s1_common as C
import s1_eval as V
import s1_models as M
import s1_train_and_probe as T

OUTD = E.RESULTS + "/s1_minilm_graph_probe"
LAMS = (0.5, 1.0, 2.0, 4.0)


def run_cell(ctx, scorer, scale, graph, lam):
    outs = V.eval_method_chains(ctx, scorer, scale, graph, lam)
    qsel = list(range(ctx.nq))
    tab = {}
    for bn in ("1K", "2K"):
        comp = outs[bn]["comp"]
        tab[bn] = {"all": V.rate(comp, qsel), "2hop": V.rate(comp, qsel, (2,), ctx), "3hop": V.rate(comp, qsel, (3,), ctx),
                   "4hop": V.rate(comp, qsel, (4,), ctx), "3+4hop": V.rate(comp, qsel, (3, 4), ctx)}
    tab["seconds"] = outs["seconds"]
    return outs, tab


def tf_table_for(ctx, S, scale, graph, lam):
    rs, ra = V.tf_ranks(ctx, S, scale, graph, lam)
    ks = np.asarray([k for _, k in ctx.trs])
    out = {"all": {"R@5": float((rs <= 5).mean()) * 100, "R@10": float((rs <= 10).mean()) * 100}}
    for k in (1, 2, 3, 4):
        m = ks == k
        if m.sum():
            out["k%d" % k] = {"R@5": float((rs[m] <= 5).mean()) * 100, "n": int(m.sum())}
    return out


def main():
    os.makedirs(OUTD, exist_ok=True)
    t0 = time.time()
    res = {"note": "읽기 전용 진단. 기존 S1_RESULT.json 미수정. λ 는 probe_dev 에서만 선택.", "lams": LAMS}
    ml, ml_cfg = T.load_minilm()
    res["minilm_cfg"] = ml_cfg
    # ---------------- probe_dev: λ 선택 ----------------
    qs, paras, sub = C.load_ds("probe")
    probe = V.Ctx("probe", qs, paras, sub)
    Demb = ml.doc_matrix(probe.paras)
    scorer = V.MiniScorer(ml, Demb, ml_cfg["tau"], probe)
    res["probe_edge_coverage"] = probe.edge_coverage()
    Qm = ml.query_matrix(T.minilm_items(probe), count=True)
    S_probe = (Qm @ Demb.T) / ml_cfg["tau"]
    probe_tab = {}
    cells = [("none", 0.0)] + [("soft", l) for l in LAMS] + [("hard", 0.0)]
    for gm, lam in cells:
        key = "%s|%g" % (gm, lam)
        probe_tab[key] = {"tf_1m": tf_table_for(probe, S_probe, "1m", gm, lam)}
        for sc in V.SCALES:
            _, tab = run_cell(probe, scorer, sc, gm, lam)
            probe_tab[key]["chain_" + sc] = tab
        E.log("probe MiniLM %s: 1M·2K·3+4 %.2f%%, 32K %.2f%%" % (
            key, probe_tab[key]["chain_1m"]["2K"]["3+4hop"], probe_tab[key]["chain_32k"]["2K"]["3+4hop"]), "s1graph")
    res["probe"] = probe_tab
    soft_rates = {l: probe_tab["soft|%g" % l]["chain_1m"]["2K"]["3+4hop"] for l in LAMS}
    lam_star = min([l for l in LAMS if soft_rates[l] == max(soft_rates.values())])
    none_rate = probe_tab["none|0"]["chain_1m"]["2K"]["3+4hop"]
    res["lock"] = {"lam_star": lam_star, "probe_soft_rates_1M_2K_3+4": soft_rates, "probe_none_rate": none_rate,
                   "gain_pp": soft_rates[lam_star] - none_rate,
                   "meets_plus_1pp_rule": bool(soft_rates[lam_star] - none_rate >= 1.0)}
    del probe, Demb, scorer, S_probe, Qm
    torch.cuda.empty_cache()
    # ---------------- holdout_eval: 단 1회 ----------------
    qs, paras, sub = C.load_ds("hold")
    hold = V.Ctx("hold", qs, paras, sub)
    Demb = ml.doc_matrix(hold.paras)
    scorer = V.MiniScorer(ml, Demb, ml_cfg["tau"], hold)
    res["hold_edge_coverage"] = hold.edge_coverage()
    Qm = ml.query_matrix(T.minilm_items(hold), count=True)
    S_hold = (Qm @ Demb.T) / ml_cfg["tau"]
    hold_tab = {}
    hold_outs = {}
    for gm, lam in (("none", 0.0), ("soft", lam_star)):
        key = "%s|%g" % (gm, lam)
        hold_tab[key] = {"tf": {sc: tf_table_for(hold, S_hold, sc, gm, lam) for sc in V.SCALES}}
        for sc in V.SCALES:
            outs, tab = run_cell(hold, scorer, sc, gm, lam)
            hold_tab[key]["chain_" + sc] = tab
            hold_outs[(key, sc)] = outs
        E.log("hold MiniLM %s: 1M·2K·3+4 %.2f%%" % (key, hold_tab[key]["chain_1m"]["2K"]["3+4hop"]), "s1graph")
    res["hold"] = hold_tab
    # 군집 부트스트랩: soft(λ*) - none (3+4홉, 2K, 규모별 + 1K)
    q34 = [qi for qi in range(hold.nq) if hold.qs[qi]["hop"] >= 3]
    comps = [hold.qs[qi]["comp"] for qi in q34]
    boot = {}
    skey = "soft|%g" % lam_star
    for sc in V.SCALES:
        for bn in ("1K", "2K"):
            a = np.asarray([hold_outs[(skey, sc)][bn]["comp"][qi] for qi in q34])
            b = np.asarray([hold_outs[("none|0", sc)][bn]["comp"][qi] for qi in q34])
            boot["%s|%s" % (sc, bn)] = V.cluster_bootstrap_diff(a, b, comps)
    res["hold_bootstrap_soft_minus_none_3+4hop"] = boot
    res["hold_minilm_query_truncation"] = dict(ml.trunc)
    res["pre_registered_ref"] = {"S1_clean_MiniLM_MDR_1M_2K_3+4": 22.00,
                                 "note": "S1 clean S1_RESULT.json 의 MiniLM_MDR(none) 1M·2K·3+4홉 체인완결 22.00%"}
    res["seconds"] = time.time() - t0
    E.jdump(res, OUTD + "/MINILM_GRAPH_PROBE.json")
    print(json.dumps({"lock": res["lock"], "hold_1M_2K_3+4": {k: v["chain_1m"]["2K"]["3+4hop"] for k, v in hold_tab.items()},
                      "boot_1M_2K": boot["1m|2K"], "seconds": res["seconds"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
