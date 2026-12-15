"""Sprint 2 학습/튜닝(probe_dev 전용) 및 최종 평가(holdout_eval 1회 잠금) 오케스트레이터.

실행:
  python s2_run.py --stage tune
  python s2_run.py --stage final [--skip-256k-full] [--auto-budget-hours 4.0]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import env_setup as E
import s2_data as D
import s2_metrics as M
import s2_reader as P
import s2_retrieval as R
import s2_wm as W

ACTIVE_ROUTE_MODES = ("q_scratch_facts", "q_next_query", "q_scratch_passages")
ACTIVE_ROUTE_ALPHAS = (0.0, 0.2, 0.4)
RAG_ORDER_MODES = ("score_desc", "hash_shuffle")


def estimate_final_seconds(per_q_times, skip_256k_full=False):
    """probe_dev 문항당 실측 처리 시간으로 holdout(600문항, N_120) 본실행 예상 시간(초) 추정."""
    t_cb = per_q_times.get("closed_book", 0.2) * 600
    t_go = per_q_times.get("gold_only", 0.5) * 600
    t_f32 = per_q_times.get("full_32k_nested", 8.0) * 120
    t_r32 = per_q_times.get("rag_32k_mdr", 8.0) * 120 * 2  # 256K, 1M
    n_256 = 120 if skip_256k_full else 600
    n_scales_wm = 2 * 600 + n_256
    t_w2k = per_q_times.get("wm_2k_batch", 0.8) * n_scales_wm
    t_of = per_q_times.get("wm_2k_oracle_filter", 0.4) * (2 * 600)
    t_sr = per_q_times.get("wm_select_reread", 1.2) * n_scales_wm
    t_ie = per_q_times.get("wm_iter_evict", 4.0) * n_scales_wm
    t_ar = per_q_times.get("wm_active_route", 3.5) * n_scales_wm
    total = t_cb + t_go + t_f32 + t_r32 + t_w2k + t_of + t_sr + t_ie + t_ar
    return {
        "total_seconds": float(total),
        "total_hours": float(total / 3600.0),
        "skip_256k_full": bool(skip_256k_full),
        "breakdown_seconds": {
            "closed_book_600": t_cb, "gold_only_600": t_go,
            "full_32k_120": t_f32, "rag_32k_2x120": t_r32,
            "wm_2k_batch": t_w2k, "wm_2k_oracle_filter": t_of,
            "wm_select_reread": t_sr, "wm_iter_evict": t_ie, "wm_active_route": t_ar,
        },
    }


def _save_raw(base_dir, cond, scale, recs):
    E.write_jsonl(recs, "%s/raw/%s_%s.jsonl" % (base_dir, cond, scale))


def try_load_completed_raw(base_dir, cond, scale, qs, q_target, mem_map=None):
    """이미 완료된 (cond, scale) .jsonl이 문항 수·qid 집합까지 완전 일치하면 디스크에서 무손실 복원."""
    path = "%s/raw/%s_%s.jsonl" % (base_dir, cond, scale)
    if not os.path.exists(path):
        return None
    try:
        recs = E.load_jsonl(path)
    except Exception:
        return None
    expected_qids = {qs[i]["qid"] for i in q_target}
    if len(recs) != len(q_target) or {r.get("qid") for r in recs} != expected_qids:
        return None
    if not all(r.get("cond") == cond and r.get("scale") == scale for r in recs):
        return None
    summ = M.aggregate_records(
        recs, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
        extra={
            "wall_seconds": float(sum(r.get("total_seconds", 0.0) for r in recs)),
            "cond": cond, "scale": scale, "reused_from_disk": True,
        },
    )
    return recs, summ


def stage_tune(args):
    t_all = time.time()
    qs, paras, sub = D.load_ds("probe", allow_holdout=False)
    ctx = D.S2Ctx("probe", qs, paras, sub)
    n30_idx = D.stratified_indices(qs, {2: 10, 3: 10, 4: 10}, salt="s2_32k_sub")
    n90_idx = D.stratified_indices(qs, {2: 30, 3: 36, 4: 24}, salt="s2_32k_sub")

    ml, ml_cfg = R.MiniLM.from_s1_checkpoint()
    t_enc0 = time.time()
    Demb = ml.doc_matrix(ctx.paras)
    corpus_enc_sec = time.time() - t_enc0
    scorer = R.MiniScorer(ml, Demb, ml_cfg["tau"], ctx)
    reader = P.QwenReader()

    try:
        # 1. closed_book & gold_only on N_90
        cb_recs, cb_sum = P.run_single_call_condition(
            reader, ctx, "closed_book", "none", n90_idx, max_bs=args.bs
        )
        _save_raw(E.TUNE_DIR, "closed_book", "none", cb_recs)
        mem_map = {r["qid"]: r["em"] for r in cb_recs}
        go_recs, go_sum = P.run_single_call_condition(
            reader, ctx, "gold_only", "none", n90_idx, mem_map=mem_map, max_bs=args.bs
        )
        _save_raw(E.TUNE_DIR, "gold_only", "none", go_recs)
        E.log("tune closed_book F1=%.2f%%, gold_only F1=%.2f%%" % (
            cb_sum["overall"]["ans_f1"], go_sum["overall"]["ans_f1"]), "s2")

        # 2. Precompute MDR 2K on N_30 (256k, 1m) and N_90 (32k, 1m)
        q0_30 = scorer.q0_cosine(n30_idx)
        pre30_256 = P.precompute_mdr_2k(ctx, scorer, "256k", n30_idx, q0_sim=q0_30)
        pre90_32 = P.precompute_mdr_2k(ctx, scorer, "32k", n90_idx)
        pre90_1m = P.precompute_mdr_2k(ctx, scorer, "1m", n90_idx)
        pre90_1m_oracle_h = P.precompute_mdr_2k(ctx, scorer, "1m", n90_idx, oracle_h=True)

        # 3. Tune rag_32k_mdr order on N_30 (256K & 1M)
        n30_pos_in_90 = [n90_idx.index(qi) for qi in n30_idx]
        q0_30_1m = pre90_1m["q0_sim"][n30_pos_in_90]
        rag_grid = {}
        for mode in RAG_ORDER_MODES:
            r256, s256 = P.run_single_call_condition(
                reader, ctx, "rag_32k_mdr", "256k", n30_idx,
                chains_by_q=pre30_256["chains"], q0_sim=q0_30, rag_order=mode,
                ret_sec_per_q=pre30_256["ret_sec_per_q"], mem_map=mem_map, max_bs=1
            )
            r1m, s1m = P.run_single_call_condition(
                reader, ctx, "rag_32k_mdr", "1m", n30_idx,
                chains_by_q=pre90_1m["chains"], q0_sim=q0_30_1m, rag_order=mode,
                ret_sec_per_q=pre90_1m["ret_sec_per_q"], mem_map=mem_map, max_bs=1
            )
            mean_f1 = 0.5 * (s256["overall"]["ans_f1"] + s1m["overall"]["ans_f1"])
            rag_grid[mode] = {"256k": s256["overall"], "1m": s1m["overall"], "mean_f1": mean_f1}
            E.log("tune rag_32k_mdr %s -> mean F1 %.2f%% (256K %.2f%%, 1M %.2f%%)" % (
                mode, mean_f1, s256["overall"]["ans_f1"], s1m["overall"]["ans_f1"]), "s2")
        best_rag_order = max(RAG_ORDER_MODES, key=lambda m: rag_grid[m]["mean_f1"])

        # 4. Tune wm_active_route (query_mode x alpha) on N_90 (1M)
        ar_grid = {}
        best_ar_key = None
        best_ar_score = None
        for qmode in ACTIVE_ROUTE_MODES:
            for alpha in ACTIVE_ROUTE_ALPHAS:
                key = "%s|a=%.1f" % (qmode, alpha)
                recs, summ = P.run_active_route(
                    reader, ctx, ml, Demb, scorer, "1m", n90_idx,
                    query_mode=qmode, alpha=alpha, mem_map=mem_map, max_bs=args.bs
                )
                ov = summ["overall"]
                f1_34 = summ["by_hop"]["3+4"]["ans_f1"]
                ar_grid[key] = {
                    "query_mode": qmode, "alpha": alpha,
                    "overall": ov, "hop34_f1": f1_34,
                }
                score_tup = (ov["ans_f1"], f1_34, ov["active_wm_sup_rec"], -alpha)
                E.log("tune active_route %s -> F1 %.2f%% (3+4 %.2f%%, AWM-Rec %.2f%%, json_ok %.2f%%)" % (
                    key, ov["ans_f1"], f1_34, ov["active_wm_sup_rec"], ov["json_ok"]), "s2")
                if best_ar_score is None or score_tup > best_ar_score:
                    best_ar_score = score_tup
                    best_ar_key = key
        best_ar_cfg = {
            "query_mode": ar_grid[best_ar_key]["query_mode"],
            "alpha": ar_grid[best_ar_key]["alpha"],
        }

        # 5. Run full comparison & parser/pointer gate on probe_dev (N_30 for 32K, N_90 for WM)
        f32_recs, f32_sum = P.run_single_call_condition(
            reader, ctx, "full_32k_nested", "32k", n30_idx, mem_map=mem_map, max_bs=1
        )
        _save_raw(E.TUNE_DIR, "full_32k_nested", "32k", f32_recs)

        w2k_90, w2k_90_sum = P.run_single_call_condition(
            reader, ctx, "wm_2k_batch", "1m", n90_idx,
            mem_by_q=pre90_1m["mem_by_q"], ret_sec_per_q=pre90_1m["ret_sec_per_q"],
            mem_map=mem_map, max_bs=min(args.bs, 12)
        )
        w2k_oh_90, w2k_oh_sum = P.run_single_call_condition(
            reader, ctx, "wm_2k_batch_oracle_h", "1m", n90_idx,
            mem_by_q=pre90_1m_oracle_h["mem_by_q"], ret_sec_per_q=pre90_1m_oracle_h["ret_sec_per_q"],
            mem_map=mem_map, max_bs=min(args.bs, 12)
        )
        of_90, of_90_sum = P.run_single_call_condition(
            reader, ctx, "wm_2k_oracle_filter", "1m", n90_idx,
            mem_by_q=pre90_1m["mem_by_q"], ret_sec_per_q=pre90_1m["ret_sec_per_q"],
            mem_map=mem_map, max_bs=args.bs
        )
        sr_90, sr_90_sum = P.run_select_reread(
            reader, ctx, "1m", n90_idx, mem_by_q=pre90_1m["mem_by_q"],
            ret_sec_per_q=pre90_1m["ret_sec_per_q"], mem_map=mem_map, max_bs=args.bs
        )
        ie_90, ie_90_sum = P.run_iter_evict(
            reader, ctx, "1m", n90_idx, mem_by_q=pre90_1m["mem_by_q"],
            ret_sec_per_q=pre90_1m["ret_sec_per_q"], mem_map=mem_map, max_bs=args.bs
        )
        ar_90, ar_90_sum = P.run_active_route(
            reader, ctx, ml, Demb, scorer, "1m", n90_idx,
            query_mode=best_ar_cfg["query_mode"], alpha=best_ar_cfg["alpha"],
            mem_map=mem_map, max_bs=args.bs
        )
        _save_raw(E.TUNE_DIR, "wm_2k_batch", "1m", w2k_90)
        _save_raw(E.TUNE_DIR, "wm_select_reread", "1m", sr_90)
        _save_raw(E.TUNE_DIR, "wm_iter_evict", "1m", ie_90)
        _save_raw(E.TUNE_DIR, "wm_active_route", "1m", ar_90)

        # Gate check on N_30 (and N_90)
        n30_set = {qs[i]["qid"] for i in n30_idx}
        gate_checks = {}
        gate_ok = True
        for cname, recs in (("wm_select_reread", sr_90), ("wm_iter_evict", ie_90), ("wm_active_route", ar_90)):
            sub30 = [r for r in recs if r["qid"] in n30_set]
            ic = sum(r["interm_calls"] for r in sub30)
            okc = sum(r["interm_json_ok"] for r in sub30)
            json_rate = (okc / ic * 100.0) if ic > 0 else 0.0
            hash_rate = float(np.mean([r["reopen_hash_ok"] for r in sub30])) * 100.0
            ok_this = (json_rate >= 95.0) and (hash_rate == 100.0)
            gate_checks[cname] = {
                "n30_interm_json_ok_rate": json_rate,
                "n30_reopen_hash_ok_rate": hash_rate,
                "n90_interm_json_ok_rate": (sum(r["interm_json_ok"] for r in recs) / max(1, sum(r["interm_calls"] for r in recs))) * 100.0,
                "n90_evicted_by_cap_total": int(sum(r["evicted_by_cap"] for r in recs)),
                "gate_ok": ok_this,
            }
            if not ok_this:
                gate_ok = False

        per_q_times = {
            "closed_book": cb_sum["overall"]["mean_total_seconds"],
            "gold_only": go_sum["overall"]["mean_total_seconds"],
            "full_32k_nested": f32_sum["overall"]["mean_total_seconds"],
            "rag_32k_mdr": rag_grid[best_rag_order]["1m"]["mean_total_seconds"],
            "wm_2k_batch": w2k_90_sum["overall"]["mean_total_seconds"],
            "wm_2k_oracle_filter": of_90_sum["overall"]["mean_total_seconds"],
            "wm_select_reread": sr_90_sum["overall"]["mean_total_seconds"],
            "wm_iter_evict": ie_90_sum["overall"]["mean_total_seconds"],
            "wm_active_route": ar_90_sum["overall"]["mean_total_seconds"],
        }
        est_full = estimate_final_seconds(per_q_times, skip_256k_full=False)
        est_skip256 = estimate_final_seconds(per_q_times, skip_256k_full=True)

        lock = {
            "seed": E.SEED,
            "rag_32k_mdr_order": best_rag_order,
            "wm_active_route": best_ar_cfg,
            "gate_ok": bool(gate_ok),
            "gate_checks": gate_checks,
            "per_q_times_probe": per_q_times,
            "estimated_final_full": est_full,
            "estimated_final_skip_256k_full": est_skip256,
            "minilm_ckpt_cfg": ml_cfg,
        }
        tune_res = {
            "lock": lock,
            "corpus_encode_seconds_probe": corpus_enc_sec,
            "minilm_truncation_probe": dict(ml.trunc),
            "rag_grid": rag_grid,
            "active_route_grid": ar_grid,
            "probe_eval": {
                "closed_book": cb_sum,
                "gold_only": go_sum,
                "full_32k_nested_n30": f32_sum,
                "wm_2k_batch_1m_n90": w2k_90_sum,
                "wm_2k_batch_oracle_h_1m_n90": w2k_oh_sum,
                "wm_2k_oracle_filter_1m_n90": of_90_sum,
                "wm_select_reread_1m_n90": sr_90_sum,
                "wm_iter_evict_1m_n90": ie_90_sum,
                "wm_active_route_1m_n90": ar_90_sum,
            },
            "seconds": time.time() - t_all,
        }
        E.jdump(lock, E.TUNE_DIR + "/locked_config.json")
        E.jdump(tune_res, E.TUNE_DIR + "/TUNE_RESULT.json")
        E.log("tune 완료 (%.0fs), gate_ok=%s, lock=%s" % (
            time.time() - t_all, gate_ok, json.dumps({"rag": best_rag_order, "ar": best_ar_cfg})), "s2")
        return lock
    finally:
        reader.close()
        ml.close()


def _bootstrap_suite(rec_maps, q120, q600, skip_256k_full):
    """사전 등록 가설 H2-1, H2-2, H2-3 군집 부트스트랩(10,000회) 및 Holm 보정 산출."""
    q120_34 = [q for q in q120 if q["hop"] in (3, 4)]
    q600_34 = [q for q in q600 if q["hop"] in (3, 4)]

    # H2-1 (n=120 paired): 32K (iv vs i) and 1M (iv vs ii) primary, plus v auxiliary and 3+4 subset
    h2_1 = {}
    p_primary = []
    primary_keys = []
    pairs_h2_1 = [
        ("32k_iv_vs_i", ("wm_iter_evict", "32k"), ("full_32k_nested", "32k"), True),
        ("1m_iv_vs_ii", ("wm_iter_evict", "1m"), ("rag_32k_mdr", "1m"), True),
        ("32k_v_vs_i_aux", ("wm_active_route", "32k"), ("full_32k_nested", "32k"), False),
        ("1m_v_vs_ii_aux", ("wm_active_route", "1m"), ("rag_32k_mdr", "1m"), False),
        ("256k_iv_vs_ii_aux", ("wm_iter_evict", "256k"), ("rag_32k_mdr", "256k"), False),
        ("256k_v_vs_ii_aux", ("wm_active_route", "256k"), ("rag_32k_mdr", "256k"), False),
    ]
    for pname, ka, kb, is_primary in pairs_h2_1:
        if ka not in rec_maps or kb not in rec_maps:
            continue
        d_f1 = M.paired_diff_from_maps(rec_maps[ka], rec_maps[kb], q120, metric="f1")
        d_f1["criterion_ge_5pp_and_ci_gt_0"] = bool(d_f1["diff_pp"] >= 5.0 and d_f1["ci_lower_gt_0"])
        d_34 = M.paired_diff_from_maps(rec_maps[ka], rec_maps[kb], q120_34, metric="f1")
        h2_1[pname] = {"overall_f1": d_f1, "hop34_f1": d_34, "is_primary": is_primary}
        if is_primary:
            p_primary.append(d_f1["p_boot_one_sided"])
            primary_keys.append(pname)
    if p_primary:
        holm = M.holm_bonferroni(p_primary, alpha=0.05)
        for item, pk in zip(holm, primary_keys):
            h2_1[pk]["holm_bonferroni"] = item

    # H2-2 (n=600 mechanism decomposition): iii -> iv_b -> iv
    h2_2 = {}
    scales_h22 = ("32k", "1m") if skip_256k_full else ("32k", "256k", "1m")
    for sc in scales_h22:
        if all((c, sc) in rec_maps for c in ("wm_2k_batch", "wm_select_reread", "wm_iter_evict")):
            d_tot = M.paired_diff_from_maps(rec_maps[("wm_iter_evict", sc)], rec_maps[("wm_2k_batch", sc)], q600, "f1")
            d_tot_34 = M.paired_diff_from_maps(rec_maps[("wm_iter_evict", sc)], rec_maps[("wm_2k_batch", sc)], q600_34, "f1")
            d_prune = M.paired_diff_from_maps(rec_maps[("wm_select_reread", sc)], rec_maps[("wm_2k_batch", sc)], q600, "f1")
            d_evict = M.paired_diff_from_maps(rec_maps[("wm_iter_evict", sc)], rec_maps[("wm_select_reread", sc)], q600, "f1")
            h2_2[sc] = {
                "iv_vs_iii_overall_f1": d_tot,
                "iv_vs_iii_hop34_f1": d_tot_34,
                "ivb_vs_iii_pruning_f1": d_prune,
                "iv_vs_ivb_eviction_f1": d_evict,
            }

    # H2-3 (n=600 active routing): v vs iii and v vs iv on 1M 3+4hop (and overall)
    h2_3 = {}
    for sc in scales_h22:
        if ("wm_active_route", sc) not in rec_maps:
            continue
        sc_d = {}
        for base_c in ("wm_2k_batch", "wm_iter_evict"):
            if (base_c, sc) not in rec_maps:
                continue
            sc_d[f"v_vs_{base_c}_34_f1"] = M.paired_diff_from_maps(
                rec_maps[("wm_active_route", sc)], rec_maps[(base_c, sc)], q600_34, "f1"
            )
            sc_d[f"v_vs_{base_c}_34_sup_rec"] = M.paired_diff_from_maps(
                rec_maps[("wm_active_route", sc)], rec_maps[(base_c, sc)], q600_34, "sup_rec"
            )
            sc_d[f"v_vs_{base_c}_34_awm_rec"] = M.paired_diff_from_maps(
                rec_maps[("wm_active_route", sc)], rec_maps[(base_c, sc)], q600_34, "active_wm_sup_rec"
            )
            sc_d[f"v_vs_{base_c}_all_f1"] = M.paired_diff_from_maps(
                rec_maps[("wm_active_route", sc)], rec_maps[(base_c, sc)], q600, "f1"
            )
        h2_3[sc] = sc_d

    return {"H2_1": h2_1, "H2_2": h2_2, "H2_3": h2_3}


def stage_final(args):
    done_path = E.FINAL_DIR + "/final_done.json"
    if os.path.exists(done_path) and not args.allow_rerun:
        raise SystemExit("holdout_eval 최종 평가는 1회만 허용된다 (final_done.json 존재). 재실행은 --allow_rerun")
    lock_path = E.TUNE_DIR + "/locked_config.json"
    if not os.path.exists(lock_path):
        raise SystemExit("locked_config.json 없음: 먼저 --stage tune 실행 필요")
    lock = E.jload(lock_path)
    if not lock.get("gate_ok"):
        raise SystemExit("probe_dev 파서/포인터 무결성 게이트 미통과(gate_ok=False): holdout_eval 진입 차단")

    t_all = time.time()
    est_full = lock["estimated_final_full"]["total_seconds"]
    skip_256k_full = bool(args.skip_256k_full or (est_full > args.auto_budget_hours * 3600.0))
    E.log("final 시작: skip_256k_full=%s (추정 %.2fh, 예산 %.2fh)" % (
        skip_256k_full, est_full / 3600.0, args.auto_budget_hours), "s2")

    qs, paras, sub = D.load_ds("hold", allow_holdout=True)
    ctx = D.S2Ctx("hold", qs, paras, sub)
    n120_idx = D.stratified_indices(qs, {2: 30, 3: 50, 4: 40}, salt="s2_32k_sub")
    all_idx = list(range(len(qs)))
    q120 = [qs[i] for i in n120_idx]
    q600 = qs

    ml, ml_cfg = R.MiniLM.from_s1_checkpoint()
    t_enc0 = time.time()
    Demb = ml.doc_matrix(ctx.paras)
    corpus_enc_sec = time.time() - t_enc0
    scorer = R.MiniScorer(ml, Demb, ml_cfg["tau"], ctx)
    reader = P.QwenReader()

    try:
        conditions = {}
        rec_maps = {}

        def record(cond, scale, recs, summ):
            key = "%s|%s" % (cond, scale)
            conditions[key] = summ
            rec_maps[(cond, scale)] = {r["qid"]: r for r in recs}
            if not summ.get("reused_from_disk"):
                _save_raw(E.FINAL_DIR, cond, scale, recs)
            ov = summ["overall"]
            tag = " [reused_from_disk=True]" if summ.get("reused_from_disk") else ""
            E.log("final %s: n=%d F1=%.2f%% EM=%.2f%% SupRec=%.2f%% AWM-Rec=%.2f%% (%.1fs)%s" % (
                key, ov["n"], ov["ans_f1"], ov["ans_em"], ov["sup_rec"], ov["active_wm_sup_rec"],
                summ["wall_seconds"], tag), "s2")

        # 1. closed_book & gold_only (600)
        cached = try_load_completed_raw(E.FINAL_DIR, "closed_book", "none", qs, all_idx, mem_map=None)
        if cached:
            cb_recs, cb_sum = cached
        else:
            cb_recs, cb_sum = P.run_single_call_condition(
                reader, ctx, "closed_book", "none", all_idx, max_bs=args.bs
            )
        mem_map = {r["qid"]: r["em"] for r in cb_recs}
        record("closed_book", "none", cb_recs, cb_sum)

        cached = try_load_completed_raw(E.FINAL_DIR, "gold_only", "none", qs, all_idx, mem_map=mem_map)
        if cached:
            go_recs, go_sum = cached
        else:
            go_recs, go_sum = P.run_single_call_condition(
                reader, ctx, "gold_only", "none", all_idx, mem_map=mem_map, max_bs=args.bs
            )
        record("gold_only", "none", go_recs, go_sum)

        # 2. ① full_32k_nested (32K, N_120)
        cached = try_load_completed_raw(E.FINAL_DIR, "full_32k_nested", "32k", qs, n120_idx, mem_map=mem_map)
        if cached:
            f32_recs, f32_sum = cached
        else:
            f32_recs, f32_sum = P.run_single_call_condition(
                reader, ctx, "full_32k_nested", "32k", n120_idx, mem_map=mem_map, max_bs=1
            )
        record("full_32k_nested", "32k", f32_recs, f32_sum)

        # 3. Precompute MDR 2K across scales where needed
        q0_all = None
        pre = {}
        rag_order = lock["rag_32k_mdr_order"]
        for sc in E.SCALES:
            q_target = n120_idx if (sc == "256k" and skip_256k_full) else all_idx
            need_pre = (
                (sc in ("256k", "1m") and try_load_completed_raw(E.FINAL_DIR, "rag_32k_mdr", sc, qs, n120_idx, mem_map=mem_map) is None)
                or (try_load_completed_raw(E.FINAL_DIR, "wm_2k_batch", sc, qs, q_target, mem_map=mem_map) is None)
                or (sc in ("32k", "1m") and try_load_completed_raw(E.FINAL_DIR, "wm_2k_oracle_filter", sc, qs, all_idx, mem_map=mem_map) is None)
                or (try_load_completed_raw(E.FINAL_DIR, "wm_select_reread", sc, qs, q_target, mem_map=mem_map) is None)
                or (try_load_completed_raw(E.FINAL_DIR, "wm_iter_evict", sc, qs, q_target, mem_map=mem_map) is None)
            )
            if need_pre:
                if q0_all is None:
                    q0_all = scorer.q0_cosine(all_idx)
                pre[sc] = P.precompute_mdr_2k(ctx, scorer, sc, all_idx, q0_sim=q0_all)

        # 4. ② rag_32k_mdr (256K & 1M, N_120)
        for sc in ("256k", "1m"):
            cached = try_load_completed_raw(E.FINAL_DIR, "rag_32k_mdr", sc, qs, n120_idx, mem_map=mem_map)
            if cached:
                r_recs, r_sum = cached
            else:
                r_recs, r_sum = P.run_single_call_condition(
                    reader, ctx, "rag_32k_mdr", sc, n120_idx,
                    chains_by_q=pre[sc]["chains"], q0_sim=q0_all[n120_idx], rag_order=rag_order,
                    ret_sec_per_q=pre[sc]["ret_sec_per_q"], mem_map=mem_map, max_bs=1
                )
            record("rag_32k_mdr", sc, r_recs, r_sum)

        # 5. ③ wm_2k_batch (32K, 256K, 1M x 600), ③-oracle-filter (32K, 1M x 600)
        ar_cfg = lock["wm_active_route"]
        for sc in E.SCALES:
            q_target = n120_idx if (sc == "256k" and skip_256k_full) else all_idx

            cached = try_load_completed_raw(E.FINAL_DIR, "wm_2k_batch", sc, qs, q_target, mem_map=mem_map)
            if cached:
                w2_recs, w2_sum = cached
            else:
                w2_recs, w2_sum = P.run_single_call_condition(
                    reader, ctx, "wm_2k_batch", sc, q_target,
                    mem_by_q=pre[sc]["mem_by_q"], ret_sec_per_q=pre[sc]["ret_sec_per_q"],
                    mem_map=mem_map, max_bs=min(args.bs, 8)
                )
            record("wm_2k_batch", sc, w2_recs, w2_sum)

            if sc in ("32k", "1m"):
                cached = try_load_completed_raw(E.FINAL_DIR, "wm_2k_oracle_filter", sc, qs, all_idx, mem_map=mem_map)
                if cached:
                    of_recs, of_sum = cached
                else:
                    of_recs, of_sum = P.run_single_call_condition(
                        reader, ctx, "wm_2k_oracle_filter", sc, all_idx,
                        mem_by_q=pre[sc]["mem_by_q"], ret_sec_per_q=pre[sc]["ret_sec_per_q"],
                        mem_map=mem_map, max_bs=args.bs
                    )
                record("wm_2k_oracle_filter", sc, of_recs, of_sum)

            cached = try_load_completed_raw(E.FINAL_DIR, "wm_select_reread", sc, qs, q_target, mem_map=mem_map)
            if cached:
                sr_recs, sr_sum = cached
            else:
                sr_recs, sr_sum = P.run_select_reread(
                    reader, ctx, sc, q_target, mem_by_q=pre[sc]["mem_by_q"],
                    ret_sec_per_q=pre[sc]["ret_sec_per_q"], mem_map=mem_map, max_bs=args.bs
                )
            record("wm_select_reread", sc, sr_recs, sr_sum)

            cached = try_load_completed_raw(E.FINAL_DIR, "wm_iter_evict", sc, qs, q_target, mem_map=mem_map)
            if cached:
                ie_recs, ie_sum = cached
            else:
                ie_recs, ie_sum = P.run_iter_evict(
                    reader, ctx, sc, q_target, mem_by_q=pre[sc]["mem_by_q"],
                    ret_sec_per_q=pre[sc]["ret_sec_per_q"], mem_map=mem_map, max_bs=args.bs
                )
            record("wm_iter_evict", sc, ie_recs, ie_sum)

            cached = try_load_completed_raw(E.FINAL_DIR, "wm_active_route", sc, qs, q_target, mem_map=mem_map)
            if cached:
                ar_recs, ar_sum = cached
            else:
                ar_recs, ar_sum = P.run_active_route(
                    reader, ctx, ml, Demb, scorer, sc, q_target,
                    query_mode=ar_cfg["query_mode"], alpha=ar_cfg["alpha"],
                    mem_map=mem_map, max_bs=args.bs
                )
            record("wm_active_route", sc, ar_recs, ar_sum)

        hypotheses = _bootstrap_suite(rec_maps, q120, q600, skip_256k_full)
        final_res = {
            "locked_config": lock,
            "skip_256k_full": skip_256k_full,
            "n_questions": len(qs),
            "n_120_qids": [qs[i]["qid"] for i in n120_idx],
            "memorized_closed_book_em1_count": int(sum(1 for v in mem_map.values() if v >= 1.0)),
            "infrastructure": {
                "corpus_paragraphs_1m": ctx.N,
                "minilm_corpus_encode_seconds": corpus_enc_sec,
                "bm25_index_build_seconds": ctx.bm25_build_seconds,
                "minilm_index_1m_fp32_bytes": int(Demb.numel() * 4),
                "minilm_index_1m_fp16_bytes": int(Demb.numel() * 2),
                "raw_passage_store_1m_bytes": int(ctx.raw_corpus_bytes),
                "kv_mib_per_1k_tokens": M.KV_MIB_PER_1K_TOKENS,
                "theoretical_256k_full_kv_gib": M.THEORETICAL_256K_KV_GIB,
                "minilm_query_truncation_final": dict(ml.trunc),
            },
            "conditions": conditions,
            "hypotheses": hypotheses,
            "seconds": time.time() - t_all,
        }
        E.jdump(final_res, E.FINAL_DIR + "/FINAL_RESULT.json")
        E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "skip_256k_full": skip_256k_full}, done_path)
        E.log("final 완료 (%.0fs)" % (time.time() - t_all), "s2")
        return final_res
    finally:
        reader.close()
        ml.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="tune")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--skip-256k-full", action="store_true")
    ap.add_argument("--auto-budget-hours", type=float, default=4.0)
    ap.add_argument("--allow_rerun", action="store_true")
    args = ap.parse_args()
    if args.stage in ("tune", "all"):
        stage_tune(args)
    if args.stage in ("final", "all"):
        stage_final(args)
    print("OK; GPU 프로세스:", E.gpu_compute_procs())


if __name__ == "__main__":
    main()
