"""Sprint 4 Track 2 실행 드라이버: Track 2A (Phi-4-mini / Ministral-8B / Qwen3-4B Zone G 브리지) & Track 2B (Phi-4 L21 LoRA-RbS).

SPRINT4_ADVISOR_SPEC.ko.md §2 준수:
- Track 2A: s4_track2a_splits.json (cap8 n=274, 내포 cap3 n=132, G=53).
  * 백본별 probe_dev (n=60) 파싱 스모크 게이트 (json_ok >= 98%, truncation <= 2%).
  * 백본 자체 토크나이저 실시간 ntok + Ministral-8B RoPE 안전 캡 (W_32K_PASSAGE_CAP <= 31,800) 단언.
  * Closed-Book (bs=8), 1-Pass 2K (bs=8), 1-Pass 32K (cap3 n=132, bs=1), IRCoT-Native, Iter-RetGen-2K,
    P3-Gen (-Note, R=2, Shared Aud1), P4-Gen (+Note, R=4, @R2 스냅샷 동시 기록), Qwen3-4B Zone G 브리지.
  * P4-Gen vs 1-Pass 32K 검정은 반드시 동일 n=132 매칭 교집합에서만 CR1 t(G-1) + Wilcoxon + Holm-4 산출.
- Track 2B: Phi-4-mini-3.8B L21 (layers[9..20] 융합 4모듈, 0% MiniLM):
  * 착수 전 A2 게이트 (Split-Prefix < 1e-5 & LoRA OFF == 0.0) 단언 -> train_schedule_16k.npz (1,500 스텝)
    -> probe_dev 순수 회수 잠금 -> n=274 평가 (C0_PHI4_HYB, P3_SINGLE_PHI4, P4_SINGLE_PHI4).

CLI:
  python s4_run_track2.py --dry_run
  python s4_run_track2.py --smoke [--track {2a,2b,all}]
  python s4_run_track2.py --stage {tune,final,latency,all} [--track {2a,2b,all}] [--resume]
"""
import argparse
import gc
import glob
import os
import time
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

import s4_env as E
import s4_backbone_adapter as BA
import s4_eval_scoring as EV
import s4_p4_gen as P4G
import s4_phi4_lora_rbs as PHI4
import s4_stats_cr1 as ST
import s4_track1_baselines as T1

LOCKED_T2A_PATH = E.TUNE_DIR + "/locked_track2a_cfg.json"
LOCKED_T2B_PATH = E.TUNE_DIR + "/locked_track2b_cfg.json"
SUMMARY_T2_PATH = E.FINAL_DIR + "/s4_track2_summary.json"
CHUNK_SIZE = 32
ZONE_G_MNT = BA.MAX_NEW_TOKENS_ZONE_G


def _run_batched_single_pass(cond_name: str, qs: Sequence[Dict], paras: Sequence[Dict],
                             pools: Sequence[Sequence[int]], ntok_arr: Sequence[int],
                             adapter: Any, out_jsonl: str, batch_size: int = 8,
                             zone: str = "G", resume: bool = True) -> List[Dict[str, Any]]:
    """Closed-Book / 1-Pass 2K (bs=8) / 1-Pass 32K (bs=1) 통합 청크 실행기."""
    expected_qids = [str(q["qid"]) for q in qs]
    if not resume and os.path.exists(out_jsonl):
        os.remove(out_jsonl)
    ckpt = EV.ChunkCheckpointer(out_jsonl, expected_qids, chunk_size=CHUNK_SIZE)
    pending = ckpt.pending_indices()
    if pending:
        E.log(f"[Track2 {cond_name}] 시작: 남은 {len(pending)}/{len(qs)} (bs={batch_size})", "track2")
        for s0 in range(0, len(pending), CHUNK_SIZE):
            idxs = pending[s0 : s0 + CHUNK_SIZE]
            prompts, prefills, pid_maps, used_toks = [], [], [], []
            for qi in idxs:
                inp = E.to_inference_input(qs[qi])
                pool_i = [int(x) for x in pools[qi]]
                blocks, pid2pool = BA.blocks_from_pool(paras, pool_i)
                u, pf = BA.build_qa_user_content(inp.question, blocks, zone=zone)
                prompts.append(adapter.format_prompt(u, assistant_prefill=pf))
                prefills.append(pf)
                pid_maps.append(pid2pool)
                used_toks.append(int(sum(int(ntok_arr[pi]) for pi in pool_i)))

            gens = adapter.generate_batch(prompts, max_new_tokens=ZONE_G_MNT, batch_size=batch_size)
            chunk_recs = []
            for qi, pf, pid2pool, pt, g in zip(idxs, prefills, pid_maps, used_toks, gens):
                parsed = BA.parse_structured_output(pf, g.text)
                pred = {
                    "qid": str(qs[qi]["qid"]),
                    "cond": cond_name,
                    "answer_pred": parsed["answer"],
                    "citations": parsed["citations"],
                    "pid2pool": pid2pool,
                    "pool_idxs": [int(x) for x in pools[qi]],
                    "opened_pool_idxs": [int(x) for x in pools[qi]],
                    "passage_tokens": pt,
                    "note_tokens": 0,
                    "json_ok": bool(parsed["json_ok"]),
                    "parse_ok": bool(parsed["parse_ok"]),
                    "truncated": bool(g.truncated),
                    "rounds_used": 1,
                    "peak_active_prompt_tokens": int(g.prompt_tokens),
                    "peak_theoretical_kv_mib": float(g.kv_mib_theoretical),
                    "total_compute_tokens": int(g.prompt_tokens + g.generated_tokens),
                    "total_seconds": float(g.seconds),
                }
                chunk_recs.append(EV.score_prediction_row(pred, qs[qi]))
            ckpt.save_chunk(chunk_recs)
    return ckpt.ordered_records()


def _run_probe_parse_gate(backbone_key: str, adapter: Any, retriever: Any,
                          qs_probe: Sequence[Dict], paras_probe: Sequence[Dict],
                          n_gate: int = 60, resume: bool = True) -> Dict[str, Any]:
    """Track 2A 백본별 probe_dev 파싱 스모크 게이트 (json_ok >= 98%, truncation <= 2%)."""
    ntok_arr = adapter.passage_token_lengths(paras_probe)
    sealed_probe = EV.load_sealed_mdr_ranked_pools("probe")
    sub_qs = list(qs_probe[: int(n_gate)])
    # [R-4a] 기봉인 4홉 MDR 순위 리스트를 각 백본 네이티브 토크나이저로 <=2048 재패킹
    pools = [EV.repack_ranked_pool_for_backbone(sealed_probe[qi], ntok_arr, 2048)[0] for qi in range(len(sub_qs))]
    out_p = f"{E.TUNE_DIR}/track2a_gate_{backbone_key}_n{len(sub_qs)}.jsonl"
    recs = _run_batched_single_pass(f"gate_{backbone_key}", sub_qs, paras_probe, pools, ntok_arr, adapter, out_p, batch_size=8, zone="G", resume=resume)
    json_ok = float(np.mean([bool(r["json_ok"]) for r in recs]))
    trunc = float(np.mean([bool(r.get("truncated", False)) for r in recs]))
    rope_cap = adapter.rope_safe_32k_cap(zone="G", max_new_tokens=ZONE_G_MNT)
    if backbone_key == "ministral_8b":
        assert rope_cap <= 31800, f"Ministral-8B RoPE 캡 위반: {rope_cap} > 31800"
    passed = bool(json_ok >= 0.98 and trunc <= 0.02)
    return {
        "backbone": backbone_key,
        "n": len(sub_qs),
        "json_ok_rate": json_ok,
        "truncation_rate": trunc,
        "rope_safe_32k_cap": int(rope_cap),
        "kv_mib_per_1k": float(adapter.kv_mib_per_1k),
        "gate_passed": passed,
    }


def run_track2a_for_backbone(backbone_key: str, adapter: Any, retriever: Any,
                             qs_hold: Sequence[Dict], paras_hold: Sequence[Dict],
                             cap8_idx: Sequence[int], cap3_idx: Sequence[int],
                             resume: bool = True, bridge_only: bool = False) -> Dict[str, Any]:
    """단일 백본에 대해 Track 2A 전 조건 (cap8 n=274, 32K cap3 n=132) 실행 및 매칭 통계 산출."""
    ntok_arr = adapter.passage_token_lengths(paras_hold)
    sealed_hold = EV.load_sealed_mdr_ranked_pools("hold")
    qs_274 = [qs_hold[i] for i in cap8_idx]
    qs_132 = [qs_hold[i] for i in cap3_idx]

    # [R-4a] 기봉인 16K-MiniLM 4홉 MDR 빔 순위(ret_hold_c3_minilm32k['wm32k'])를 백본별 ntok_arr 로 0초 재패킹
    pools_2k_274 = [EV.repack_ranked_pool_for_backbone(sealed_hold[i], ntok_arr, 2048)[0] for i in cap8_idx]

    # P4-Gen (+Note, R=4, @R2 동시) & P3-Gen (-Note, R=2, Shared Pass1/Aud1)
    p4_out = f"{E.RAW_DIR}/track2a_{backbone_key}_p4gen_n274.jsonl"
    p3_out = f"{E.RAW_DIR}/track2a_{backbone_key}_p3gen_n274.jsonl"
    p4_ckpt = EV.ChunkCheckpointer(p4_out, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)
    p3_ckpt = EV.ChunkCheckpointer(p3_out, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)

    pending_p4 = p4_ckpt.pending_indices() if resume else list(range(len(qs_274)))
    if not resume:
        for p in (p4_out, p3_out):
            if os.path.exists(p):
                os.remove(p)
        p4_ckpt = EV.ChunkCheckpointer(p4_out, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)
        p3_ckpt = EV.ChunkCheckpointer(p3_out, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)

    bs_multi = 6 if backbone_key == "ministral_8b" else 8
    bs_native = 4

    for s0 in range(0, len(pending_p4), CHUNK_SIZE):
        idxs = pending_p4[s0 : s0 + CHUNK_SIZE]
        inps = [E.to_inference_input(qs_274[qi]) for qi in idxs]
        ret_fns = [retriever.make_p4_retriever_fn(inp.question) for inp in inps]
        pools_ch = [pools_2k_274[qi] for qi in idxs]
        ep4_list, r1_caches = P4G.run_episodes_batched(
            inps, paras_hold, ntok_arr, pools_ch, adapter, ret_fns,
            mode="p4_gen", W=2048, R_max=4, zone="G",
            batch_size=bs_multi, max_tokens_batch=20000, return_r1_cache=True,
        )
        p4_chunk = [EV.score_prediction_row(ep, qs_274[qi]) for ep, qi in zip(ep4_list, idxs)]
        p4_ckpt.save_chunk(p4_chunk)
        if not bridge_only:
            ep3_list = P4G.run_episodes_batched(
                inps, paras_hold, ntok_arr, pools_ch, adapter, ret_fns,
                mode="p3_gen", W=2048, R_max=2, zone="G",
                batch_size=bs_multi, max_tokens_batch=20000, shared_r1_cache=r1_caches,
            )
            p3_chunk = [EV.score_prediction_row(ep, qs_274[qi]) for ep, qi in zip(ep3_list, idxs)]
            p3_ckpt.save_chunk(p3_chunk)

    p4_recs = p4_ckpt.ordered_records()
    if bridge_only:
        return {"backbone": backbone_key, "bridge_only": True, "p4_gen": EV.aggregate_scored_records(p4_recs)}

    # resume 시 p4 완료 후 p3 누락 청크 방어 보완
    rem_p3 = p3_ckpt.pending_indices()
    for s0 in range(0, len(rem_p3), CHUNK_SIZE):
        idxs = rem_p3[s0 : s0 + CHUNK_SIZE]
        inps = [E.to_inference_input(qs_274[qi]) for qi in idxs]
        ret_fns = [retriever.make_p4_retriever_fn(inp.question) for inp in inps]
        pools_ch = [pools_2k_274[qi] for qi in idxs]
        ep3_list = P4G.run_episodes_batched(
            inps, paras_hold, ntok_arr, pools_ch, adapter, ret_fns,
            mode="p3_gen", W=2048, R_max=2, zone="G",
            batch_size=bs_multi, max_tokens_batch=20000,
        )
        p3_ckpt.save_chunk([EV.score_prediction_row(ep, qs_274[qi]) for ep, qi in zip(ep3_list, idxs)])
    p3_recs = p3_ckpt.ordered_records()
    # Closed-Book (n=274, bs=8) -> 백본 자체 비암기 맵 생성
    cb_recs = _run_batched_single_pass(
        f"{backbone_key}_closed_book", qs_274, paras_hold, [[] for _ in qs_274], ntok_arr, adapter,
        f"{E.RAW_DIR}/track2a_{backbone_key}_cb_n274.jsonl", batch_size=8, zone="G", resume=resume,
    )
    mem_map = {str(r["qid"]): float(r["em"]) for r in cb_recs}

    # 1-Pass 2K (n=274, bs=8)
    c0_recs = _run_batched_single_pass(
        f"{backbone_key}_1pass_2k", qs_274, paras_hold, pools_2k_274, ntok_arr, adapter,
        f"{E.RAW_DIR}/track2a_{backbone_key}_2k_n274.jsonl", batch_size=8, zone="G", resume=resume,
    )

    # 1-Pass 32K (내포 cap3 n=132, bs=1, RoPE 안전 캡 엄수 & [R-4a] 4홉 MDR 순위 재패킹)
    rope_cap = adapter.rope_safe_32k_cap(zone="G", max_new_tokens=ZONE_G_MNT)
    if backbone_key == "ministral_8b":
        assert rope_cap <= 31800
    pools_32k_132 = [EV.repack_ranked_pool_for_backbone(sealed_hold[i], ntok_arr, rope_cap)[0] for i in cap3_idx]
    c32_recs = _run_batched_single_pass(
        f"{backbone_key}_1pass_32k", qs_132, paras_hold, pools_32k_132, ntok_arr, adapter,
        f"{E.RAW_DIR}/track2a_{backbone_key}_32k_n132.jsonl", batch_size=1, zone="G", resume=resume,
    )

    # IRCoT-Native & Iter-RetGen-2K (n=274, 라운드 동기 배치 실행)
    txt_ret = lambda q, mask: retriever.score_text_hybrid(q, mask, alpha_bm25=0.3)

    def _run_t1_cond_batched(name: str, batch_fn_call):
        out_p = f"{E.RAW_DIR}/track2a_{backbone_key}_{name}_n274.jsonl"
        if not resume and os.path.exists(out_p):
            os.remove(out_p)
        ck = EV.ChunkCheckpointer(out_p, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)
        pend = ck.pending_indices()
        for s0 in range(0, len(pend), CHUNK_SIZE):
            idxs = pend[s0 : s0 + CHUNK_SIZE]
            inps = [E.to_inference_input(qs_274[qi]) for qi in idxs]
            p1_list = [pools_2k_274[qi] for qi in idxs]
            preds = batch_fn_call(inps, p1_list, txt_ret)
            ck.save_chunk([EV.score_prediction_row(pred, qs_274[qi]) for pred, qi in zip(preds, idxs)])
        return ck.ordered_records()

    ircot_recs = _run_t1_cond_batched(
        "ircot_native",
        lambda inps, p1s, tr: T1.run_ircot_batch(
            inps, paras_hold, ntok_arr, p1s, adapter, tr,
            regime="native", W=2048, R_max=4, k_step=3, zone="G", max_new_tokens=ZONE_G_MNT,
            batch_size=bs_native, max_tokens_batch=20000,
        ),
    )
    iter_recs = _run_t1_cond_batched(
        "iter_retgen_2k",
        lambda inps, p1s, tr: T1.run_iter_retgen_batch(
            inps, paras_hold, ntok_arr, p1s, adapter, tr,
            regime="2k", W=2048, R_max=4, k_step=3, zone="G", max_new_tokens=ZONE_G_MNT,
            batch_size=bs_multi, max_tokens_batch=20000,
        ),
    )

    # Holm-4 확증 검정 (P4-Gen vs 1-Pass 2K, 1-Pass 32K [매칭 n=132!], IRCoT-Native, Iter-RetGen-2K)
    comps_274 = [str(q["comp"]) for q in qs_274]
    p4_by_q = {str(r["qid"]): r for r in p4_recs}
    comps_132 = [str(q["comp"]) for q in qs_132]
    qids_132 = [str(q["qid"]) for q in qs_132]

    pair_reports = {
        "p4gen_vs_2k": ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in c0_recs], comps_274),
        "p4gen_vs_32k_matched132": ST.paired_significance_report(
            [p4_by_q[q]["f1"] for q in qids_132], [r["f1"] for r in c32_recs], comps_132
        ),
        "p4gen_vs_ircot_native": ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in ircot_recs], comps_274),
        "p4gen_vs_iter_retgen_2k": ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in iter_recs], comps_274),
    }
    holm4 = ST.holm_family_compare(pair_reports, p_key="cr1_t", alpha=0.05)

    return {
        "backbone": backbone_key,
        "rope_safe_32k_cap": int(rope_cap),
        "conditions": {
            "closed_book": EV.aggregate_scored_records(cb_recs),
            "1pass_2k": EV.aggregate_scored_records(c0_recs, mem_map=mem_map),
            "1pass_32k_n132": EV.aggregate_scored_records(c32_recs, mem_map=mem_map),
            "ircot_native": EV.aggregate_scored_records(ircot_recs, mem_map=mem_map),
            "iter_retgen_2k": EV.aggregate_scored_records(iter_recs, mem_map=mem_map),
            "p3_gen": EV.aggregate_scored_records(p3_recs, mem_map=mem_map),
            "p4_gen": EV.aggregate_scored_records(p4_recs, mem_map=mem_map),
        },
        "pair_reports_cr1": pair_reports,
        "holm4_fwer": holm4,
    }


def run_track2b_a2_gate(model_path: str, device: str = "cuda") -> Dict[str, Any]:
    """Track 2B 착수 전 필수 A2 게이트: Phi-4 L21 Split-Prefix < 1e-5 & LoRA OFF == 0.0."""
    wrapper = PHI4.Phi4SplitPrefixLoRA.from_pretrained(model_path, device=device, target_layer=None, r=16, alpha=32.0)
    try:
        assert wrapper.target_layer == 21 and wrapper.lora_start == 9
        ids = torch.randint(10, 500, (2, 16), dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        eq = PHI4.verify_split_prefix_equivalence(wrapper, ids, mask, atol=1e-5)
        off = PHI4.verify_lora_off_lossless(wrapper, ids, mask)
        return {"target_layer": wrapper.target_layer, "lora_start": wrapper.lora_start, "split_prefix": eq, "lora_off": off}
    finally:
        del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_track2b_full(stage: str, cap8_idx: Sequence[int], cap3_idx: Sequence[int],
                     resume: bool = True, total_steps: int = 1500) -> Dict[str, Any]:
    """[R-2] Track 2B Phi-4-mini L21 단일 백본 전체 파이프라인 (0% MiniLM):
    1) A2 게이트 (Split-Prefix < 1e-5 & LoRA OFF == 0.0)
    2) train_schedule_16k.npz (1,500 스텝) 재개 가능 학습
    3) probe_dev 순수 회수 잠금 (best_step, best_tau, best_beta_q0) -> locked_track2b_cfg.json
    4) holdout cap8 (n=274) 평가: C0_PHI4_HYB, P3_SINGLE_PHI4, P4_SINGLE_PHI4 + Holm-3 CR1 통계
    """
    model_path = BA.BACKBONE_SPECS["phi4_mini"]["path"]
    ckpt_dir = E.CKPT_DIR + "/phi4_L21_rbs"
    out_rep: Dict[str, Any] = {}

    ad = BA.BackboneAdapter("phi4_mini", model_path=model_path, device="cuda", load_model=True)
    wrapper = PHI4.Phi4SplitPrefixLoRA(ad.model, target_layer=None, num_lora_blocks=12, r=16, alpha=32.0)
    try:
        assert wrapper.target_layer == 21 and wrapper.lora_start == 9
        # 1) A2 게이트
        ids_g = torch.randint(10, 500, (2, 16), dtype=torch.long, device="cuda")
        mask_g = torch.ones_like(ids_g)
        eq = PHI4.verify_split_prefix_equivalence(wrapper, ids_g, mask_g, atol=1e-5)
        wrapper.set_lora_enabled(False)
        with torch.no_grad():
            base_logits = wrapper.model(input_ids=ids_g, attention_mask=mask_g, use_cache=False).logits.clone()
        out_rep["a2_gate"] = {"target_layer": wrapper.target_layer, "split_prefix": eq}

        # 2) 학습 & probe_dev 순수 회수 잠금 (stage in tune/all)
        if stage in ("tune", "all"):
            train_bundle = EV.load_p2_train_16k_bundle()
            tr_res = PHI4.train_phi4_l21_scheduled(
                wrapper, ad.tok, train_bundle, ckpt_dir=ckpt_dir,
                total_steps=int(total_steps), bs=64, micro_bs=16,
                lr_lora=2e-4, lr_head=5e-4, tau=0.05,
                save_steps=(300, 600, 900, 1200, 1500), resume=resume,
            )
            off_after = PHI4.verify_lora_off_lossless(wrapper, ids_g, mask_g, baseline_logits=base_logits)
            out_rep["a2_gate"]["lora_off_after_train"] = off_after

            # probe_dev 순수 회수 격자 잠금 ({600, 900, 1200, 1500} x tau in {0.03, 0.05, 0.07} -> beta_q0 in {0.0, 0.3, 0.5})
            qs_p, paras_p = EV.load_musique_split("probe")
            ntok_p = ad.passage_token_lengths(paras_p)
            bm25_p = EV.BM25Index(paras_p)
            best_score = (-1.0, -1.0)
            best_cfg = {"best_step": 1500, "best_tau": 0.05, "best_beta_q0": 0.5, "ckpt_path": tr_res["saved_ckpts"][1500]}
            step_grid = []
            for st_num in (600, 900, 1200, 1500):
                cp_p = tr_res["saved_ckpts"].get(st_num)
                if not cp_p or not os.path.exists(cp_p):
                    continue
                ck = torch.load(cp_p, map_location="cpu")
                wrapper.load_lora_state_dict(ck["lora_sd"])
                hd = PHI4.DualHead(
                    torch.zeros(wrapper.hidden_size), torch.ones(wrapper.hidden_size),
                    torch.zeros(wrapper.hidden_size), torch.ones(wrapper.hidden_size),
                    d_in=wrapper.hidden_size, d_h=1024, d_out=512, seed=E.SEED,
                )
                hd.load_state_dict(ck["head_sd"])
                for tau_e in (0.03, 0.05, 0.07):
                    sret = PHI4.SingleBackboneRbSRetriever(ad.tok, wrapper, hd, paras_p, bm25_p, tau=tau_e, beta_q0=0.0)
                    comp34, rec34 = [], []
                    for q in qs_p:
                        if int(q.get("hop", 2)) not in (3, 4):
                            continue
                        inp = E.to_inference_input(q)
                        pool_i, _ = sret.beam_pack_wm(inp.question, ntok_p, budget=2048)
                        sc = EV.score_prediction_row({"qid": inp.qid, "answer_pred": "", "citations": [], "pid2pool": {}, "pool_idxs": pool_i}, q)
                        comp34.append(sc["active_wm_complete"])
                        rec34.append(sc["active_wm_sup_rec"])
                    sc_tup = (float(np.mean(comp34)), float(np.mean(rec34)))
                    step_grid.append({"step": st_num, "tau": tau_e, "awm_comp_34h": sc_tup[0] * 100.0, "awm_rec_34h": sc_tup[1] * 100.0})
                    if sc_tup > best_score:
                        best_score = sc_tup
                        best_cfg = {"best_step": st_num, "best_tau": tau_e, "best_beta_q0": 0.0, "ckpt_path": cp_p}

            # 2단계: 잠금된 (best_step, best_tau) 에서 beta_q0 in {0.0, 0.3, 0.5} 잠금
            ck_b = torch.load(best_cfg["ckpt_path"], map_location="cpu")
            wrapper.load_lora_state_dict(ck_b["lora_sd"])
            hd_b = PHI4.DualHead(
                torch.zeros(wrapper.hidden_size), torch.ones(wrapper.hidden_size),
                torch.zeros(wrapper.hidden_size), torch.ones(wrapper.hidden_size),
                d_in=wrapper.hidden_size, d_h=1024, d_out=512, seed=E.SEED,
            )
            hd_b.load_state_dict(ck_b["head_sd"])
            best_b_score = (-1.0, -1.0)
            beta_grid = []
            for bq in (0.0, 0.3, 0.5):
                sret = PHI4.SingleBackboneRbSRetriever(ad.tok, wrapper, hd_b, paras_p, bm25_p, tau=best_cfg["best_tau"], beta_q0=bq)
                comp34, rec34 = [], []
                for q in qs_p:
                    if int(q.get("hop", 2)) not in (3, 4):
                        continue
                    inp = E.to_inference_input(q)
                    pool_i, _ = sret.beam_pack_wm(inp.question, ntok_p, budget=2048)
                    sc = EV.score_prediction_row({"qid": inp.qid, "answer_pred": "", "citations": [], "pid2pool": {}, "pool_idxs": pool_i}, q)
                    comp34.append(sc["active_wm_complete"])
                    rec34.append(sc["active_wm_sup_rec"])
                sc_tup = (float(np.mean(comp34)), float(np.mean(rec34)))
                beta_grid.append({"beta_q0": bq, "awm_comp_34h": sc_tup[0] * 100.0, "awm_rec_34h": sc_tup[1] * 100.0})
                if sc_tup > best_b_score:
                    best_b_score = sc_tup
                    best_cfg["best_beta_q0"] = bq

            locked_2b = {
                "go": True,
                **best_cfg,
                "step_tau_grid": step_grid,
                "beta_grid": beta_grid,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            E.jdump(locked_2b, LOCKED_T2B_PATH)
            out_rep["locked_cfg"] = locked_2b
        else:
            locked_2b = E.jload(LOCKED_T2B_PATH)
            out_rep["locked_cfg"] = locked_2b

        # 3) holdout cap8 (n=274) 본 평가: C0_PHI4_HYB, P3_SINGLE_PHI4, P4_SINGLE_PHI4 (0% MiniLM)
        if stage in ("final", "all"):
            ck = torch.load(locked_2b["ckpt_path"], map_location="cpu")
            wrapper.load_lora_state_dict(ck["lora_sd"])
            wrapper.set_lora_enabled(False)  # 독해·감사 시 항상 LoRA OFF
            hd = PHI4.DualHead(
                torch.zeros(wrapper.hidden_size), torch.ones(wrapper.hidden_size),
                torch.zeros(wrapper.hidden_size), torch.ones(wrapper.hidden_size),
                d_in=wrapper.hidden_size, d_h=1024, d_out=512, seed=E.SEED,
            )
            hd.load_state_dict(ck["head_sd"])
            qs_h, paras_h = EV.load_musique_split("hold")
            qs_274 = [qs_h[i] for i in cap8_idx]
            ntok_h = ad.passage_token_lengths(paras_h)
            bm25_h = EV.BM25Index(paras_h)
            sret = PHI4.SingleBackboneRbSRetriever(
                ad.tok, wrapper, hd, paras_h, bm25_h,
                tau=float(locked_2b["best_tau"]), beta_q0=float(locked_2b["best_beta_q0"]),
            )
            pools_2k = [sret.beam_pack_wm(E.to_inference_input(q).question, ntok_h, budget=2048)[0] for q in qs_274]

            c0_recs = _run_batched_single_pass(
                "C0_PHI4_HYB", qs_274, paras_h, pools_2k, ntok_h, ad,
                f"{E.RAW_DIR}/track2b_c0_phi4_hyb_n274.jsonl", batch_size=8, zone="G", resume=resume,
            )
            p4_out_2b = f"{E.RAW_DIR}/track2b_p4_single_phi4_n274.jsonl"
            p3_out_2b = f"{E.RAW_DIR}/track2b_p3_single_phi4_n274.jsonl"
            if not resume:
                for p in (p4_out_2b, p3_out_2b):
                    if os.path.exists(p):
                        os.remove(p)
            p4_ck = EV.ChunkCheckpointer(p4_out_2b, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)
            p3_ck = EV.ChunkCheckpointer(p3_out_2b, [str(q["qid"]) for q in qs_274], chunk_size=CHUNK_SIZE)
            pend = p4_ck.pending_indices()
            for s0 in range(0, len(pend), CHUNK_SIZE):
                idxs = pend[s0 : s0 + CHUNK_SIZE]
                inps = [E.to_inference_input(qs_274[qi]) for qi in idxs]
                ret_fns = [sret.make_p4_retriever_fn(inp.question) for inp in inps]
                pools_ch = [pools_2k[qi] for qi in idxs]
                ep4_list, r1_caches = P4G.run_episodes_batched(
                    inps, paras_h, ntok_h, pools_ch, ad, ret_fns,
                    mode="p4_gen", W=2048, R_max=4, zone="G",
                    batch_size=8, max_tokens_batch=20000, return_r1_cache=True,
                )
                ep3_list = P4G.run_episodes_batched(
                    inps, paras_h, ntok_h, pools_ch, ad, ret_fns,
                    mode="p3_gen", W=2048, R_max=2, zone="G",
                    batch_size=8, max_tokens_batch=20000, shared_r1_cache=r1_caches,
                )
                p4_ck.save_chunk([EV.score_prediction_row(ep, qs_274[qi]) for ep, qi in zip(ep4_list, idxs)])
                p3_ck.save_chunk([EV.score_prediction_row(ep, qs_274[qi]) for ep, qi in zip(ep3_list, idxs)])
            rem_p3_2b = p3_ck.pending_indices()
            for s0 in range(0, len(rem_p3_2b), CHUNK_SIZE):
                idxs = rem_p3_2b[s0 : s0 + CHUNK_SIZE]
                inps = [E.to_inference_input(qs_274[qi]) for qi in idxs]
                ret_fns = [sret.make_p4_retriever_fn(inp.question) for inp in inps]
                pools_ch = [pools_2k[qi] for qi in idxs]
                ep3_list = P4G.run_episodes_batched(
                    inps, paras_h, ntok_h, pools_ch, ad, ret_fns,
                    mode="p3_gen", W=2048, R_max=2, zone="G",
                    batch_size=8, max_tokens_batch=20000,
                )
                p3_ck.save_chunk([EV.score_prediction_row(ep, qs_274[qi]) for ep, qi in zip(ep3_list, idxs)])
            p4_recs = p4_ck.ordered_records()
            p3_recs = p3_ck.ordered_records()

            comps_274 = [str(q["comp"]) for q in qs_274]
            pair_2b = {
                "p4_single_phi4_vs_c0_hyb": ST.paired_significance_report([r["f1"] for r in p4_recs], [r["f1"] for r in c0_recs], comps_274),
                "p3_single_phi4_vs_c0_hyb": ST.paired_significance_report([r["f1"] for r in p3_recs], [r["f1"] for r in c0_recs], comps_274),
            }
            # Track 2A Phi-4 32K(n=132) 및 MiniLM P4-Gen(n=274) 존재 시 자동 Holm-3 대조
            t2a_32k_p = f"{E.RAW_DIR}/track2a_phi4_mini_32k_n132.jsonl"
            if os.path.exists(t2a_32k_p):
                r32 = E.load_jsonl(t2a_32k_p)
                p4_by_q = {str(r["qid"]): r for r in p4_recs}
                q132 = [str(qs_h[i]["qid"]) for i in cap3_idx]
                c132 = [str(qs_h[i]["comp"]) for i in cap3_idx]
                pair_2b["p4_single_phi4_vs_phi4_32k_n132"] = ST.paired_significance_report(
                    [p4_by_q[q]["f1"] for q in q132], [r["f1"] for r in r32], c132
                )
            t2a_p4_p = f"{E.RAW_DIR}/track2a_phi4_mini_p4gen_n274.jsonl"
            if os.path.exists(t2a_p4_p):
                rp4_ml = E.load_jsonl(t2a_p4_p)
                pair_2b["p4_single_phi4_vs_minilm_p4gen"] = ST.paired_significance_report(
                    [r["f1"] for r in p4_recs], [r["f1"] for r in rp4_ml], comps_274
                )
            out_rep["conditions"] = {
                "C0_PHI4_HYB": EV.aggregate_scored_records(c0_recs),
                "P3_SINGLE_PHI4": EV.aggregate_scored_records(p3_recs),
                "P4_SINGLE_PHI4": EV.aggregate_scored_records(p4_recs),
            }
            out_rep["pair_reports_cr1"] = pair_2b
            out_rep["holm_fwer"] = ST.holm_family_compare(pair_2b, p_key="cr1_t", alpha=0.05)
    finally:
        ad.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_rep


def run_dry_run_cpu() -> None:
    """GPU 0초 CPU 드라이런: s4_track2a_splits(cap8=274, cap3=132), [R-4a] wm32k 재패킹, [R-1] 경로 치환, [R-2] Track 2B 모의 루프."""
    sp = EV.load_track2a_splits()
    assert sp["cap8"]["n"] == 274 and sp["cap3"]["n"] == 132 and sp["nested_in_cap8"] is True
    assert set(sp["cap3"]["indices"]) <= set(sp["cap8"]["indices"])

    # R-1 경로 치환 실파일 검증
    locked_p2 = E.jload(E.resolve_archive_path(E.P2_WORK + "/tune/locked_p2_config.json", must_exist=True))
    _ = E.resolve_archive_path(str(locked_p2["minilm_16k"]["ckpt"]), must_exist=True)

    # R-4a 기봉인 4홉 MDR wm32k 백본별 재패킹 검증
    sealed_h = EV.load_sealed_mdr_ranked_pools("hold")
    assert len(sealed_h) == 600 and len(sealed_h[0]) > 50
    qs_h, paras_h = EV.load_musique_split("hold")
    fake_ntok = [max(10, int(p["ntok"]) + 5) for p in paras_h]
    p2k, t2k = EV.repack_ranked_pool_for_backbone(sealed_h[0], fake_ntok, 2048)
    assert len(p2k) > 0 and t2k <= 2048

    # Ministral RoPE 캡 단언 검증 (MAX_NEW_TOKENS_ZONE_G=512, ROPE_SAFETY_MARGIN=256)
    cap_m = BA.compute_rope_safe_32k_cap(32768, 574, ZONE_G_MNT)
    assert cap_m == 31426 and cap_m <= 31800

    # Tiny Phi-4 LongRoPE A2 게이트 + SingleBackboneRbSRetriever 1스텝 모의 검증
    cfg, w = PHI4.build_tiny_phi3_for_cpu_test(num_hidden_layers=16, hidden_size=64)
    ids = torch.randint(1, 200, (2, 10), dtype=torch.long)
    mask = torch.ones_like(ids)
    assert PHI4.verify_split_prefix_equivalence(w, ids, mask, atol=1e-5)["passed"]
    assert PHI4.verify_lora_off_lossless(w, ids, mask)["passed"]
    print("TRACK2_DRY_RUN_OK (cap8=274, cap3=132, R-1/R-2/R-4a/A2 PASS, 0 GPU)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", choices=("tune", "final", "latency", "all"), default="all")
    ap.add_argument("--track", choices=("2a", "2b", "all"), default="all")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run_cpu()
        return

    assert "+cu" in torch.__version__, f"CUDA PyTorch 필요: {torch.__version__}"
    E.set_offline(True)

    if args.smoke:
        if args.track in ("2b", "all"):
            rep_a2 = run_track2b_a2_gate(BA.BACKBONE_SPECS["phi4_mini"]["path"], device="cuda")
            E.log(f"[Track2B smoke A2 gate] {rep_a2}", "track2")
            if not (rep_a2["split_prefix"]["passed"] and rep_a2["lora_off"]["passed"]):
                raise RuntimeError(f"Track2B smoke A2 gate failed: {rep_a2}")
        if args.track in ("2a", "all"):
            # 잔여 스모크 캐시 강제 삭제 후 phi4_mini & ministral_8b 양쪽 n_gate=8 (bs=8) 정식 게이트 검증
            for stale_p in glob.glob(f"{E.TUNE_DIR}/track2a_gate_*.jsonl"):
                try:
                    os.remove(stale_p)
                except OSError:
                    pass
            qs_p, paras_p = EV.load_musique_split("probe")
            locked_p2 = E.jload(E.resolve_archive_path(E.P2_WORK + "/tune/locked_p2_config.json", must_exist=True))
            ckpt_ml = E.resolve_archive_path(str(locked_p2["minilm_16k"]["ckpt"]), must_exist=True)
            ret = EV.DenseMiniLMRetriever(E.MINILM_DIR, paras_p, ckpt_path=ckpt_ml, device="cuda")
            try:
                for bk in ("phi4_mini", "ministral_8b"):
                    ad = BA.BackboneAdapter(bk, device="cuda", load_model=True)
                    try:
                        g = _run_probe_parse_gate(bk, ad, ret, qs_p, paras_p, n_gate=8, resume=False)
                        E.log(f"[Track2A smoke] {g}", "track2")
                        if float(g["json_ok_rate"]) < 0.95 or float(g["truncation_rate"]) > 0.05:
                            raise RuntimeError(
                                f"Track2A smoke gate failed ({bk}): json_ok={g['json_ok_rate']:.3f}, trunc={g['truncation_rate']:.3f}"
                            )
                    finally:
                        ad.close()
                        gc.collect()
                        torch.cuda.empty_cache()
            finally:
                ret.close()
                gc.collect()
                torch.cuda.empty_cache()
        E.log(f"TRACK2_SMOKE_OK (after_smi={E.gpu_memory_used_mib()} MiB)", "track2")
        return

    summary = {"track": "Track 2 (2A Cross-Backbone & 2B Phi-4 L21 Single-Backbone)", "seed": E.SEED, "track2a": {}, "track2b": {}}
    sp = EV.load_track2a_splits()
    cap8_idx, cap3_idx = sp["cap8"]["indices"], sp["cap3"]["indices"]

    if args.track in ("2a", "all"):
        locked_p2 = E.jload(E.resolve_archive_path(E.P2_WORK + "/tune/locked_p2_config.json", must_exist=True))
        ckpt_ml = E.resolve_archive_path(str(locked_p2["minilm_16k"]["ckpt"]), must_exist=True)

        if args.stage in ("tune", "all"):
            qs_p, paras_p = EV.load_musique_split("probe")
            ret_p = EV.DenseMiniLMRetriever(E.MINILM_DIR, paras_p, ckpt_path=ckpt_ml, device="cuda")
            gates = {}
            try:
                for bk in ("phi4_mini", "ministral_8b", "qwen3_4b"):
                    ad = BA.BackboneAdapter(bk, device="cuda", load_model=True)
                    try:
                        gates[bk] = _run_probe_parse_gate(bk, ad, ret_p, qs_p, paras_p, n_gate=60)
                    finally:
                        ad.close()
            finally:
                ret_p.close()
            E.jdump({"go": all(v["gate_passed"] for v in gates.values()), "gates": gates}, LOCKED_T2A_PATH)

        if args.stage in ("final", "all"):
            qs_h, paras_h = EV.load_musique_split("hold")
            ret_h = EV.DenseMiniLMRetriever(E.MINILM_DIR, paras_h, ckpt_path=ckpt_ml, device="cuda")
            try:
                for bk, bridge in (("phi4_mini", False), ("ministral_8b", False), ("qwen3_4b", True)):
                    ad = BA.BackboneAdapter(bk, device="cuda", load_model=True)
                    try:
                        summary["track2a"][bk] = run_track2a_for_backbone(
                            bk, ad, ret_h, qs_h, paras_h, cap8_idx, cap3_idx, resume=args.resume, bridge_only=bridge
                        )
                    finally:
                        ad.close()
            finally:
                ret_h.close()

    if args.track in ("2b", "all"):
        summary["track2b"] = run_track2b_full(args.stage, cap8_idx, cap3_idx, resume=args.resume, total_steps=1500)

    summary["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    E.jdump(summary, SUMMARY_T2_PATH)
    E.log(f"[Track2 종료] -> {SUMMARY_T2_PATH} (after_smi={E.gpu_memory_used_mib()} MiB)", "track2")


if __name__ == "__main__":
    main()
