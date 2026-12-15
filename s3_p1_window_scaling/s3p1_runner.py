"""Sprint 3 Phase 1 (P1a 작업기억 W* 곡선 + P1b K=4 다중 체인 투표) 실행 오케스트레이터.

저장 경로: ${SLPM_ARCHIVE_ROOT:-./data}/working_memory_s3_p1/
기존 S1/S2 코드·결과는 읽기 전용으로만 참조한다.

실행:
  python s3p1_runner.py --stage p1a_n120
  python s3p1_runner.py --stage p1a_aux600
  python s3p1_runner.py --stage p1b
  python s3p1_runner.py --stage all
"""
import argparse
import gc
import os
import sys
import time

S3P1_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
S2_CODE_DIR = os.path.abspath(S3P1_CODE_DIR + "/../working_memory_s2").replace("\\", "/")
for _p in (S3P1_CODE_DIR, S2_CODE_DIR):
    if _p not in sys.path:
        sys.path.append(_p)
# working_memory_s3_p1 우선
if sys.path[0] != S3P1_CODE_DIR:
    sys.path.insert(0, S3P1_CODE_DIR)

import numpy as np
import torch

import env_setup as E
import s2_metrics as M2
import s2_reader as P2
import s2_wm as W2
import s3p1_p1b_prompts as P1B

try:
    import s3p1_data_retrieval as DR
    import s3p1_metrics as M3
except ImportError:
    DR = None
    M3 = None

S3P1_WORK = E.D_ROOT + "/working_memory_s3_p1"
RAW_DIR = S3P1_WORK + "/raw"
CACHE_DIR = S3P1_WORK + "/cache"
LOG_DIR = S3P1_WORK + "/logs"
for _d in (S3P1_WORK, RAW_DIR, CACHE_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

P1A_BUDGETS_N120 = (512, 1024, 2048, 4096, 8192, 16384, 32000)
P1A_BUDGETS_AUX600 = (512, 1024, 2048, 4096, 8192)
GATE_64K_MIB = 28672.0  # 28 GiB
MAX_NEW_TOKENS = P1B.MAX_NEW_TOKENS_P1  # 256


def s3_log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    try:
        with open(LOG_DIR + "/p1.log", "a", encoding="utf8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def batch_cfg_for_budget(budget):
    if budget <= 8192:
        return 8, 12000
    if budget <= 16384:
        return 2, 20000
    return 1, 70000


def _reset_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.max_memory_allocated() / (2 ** 20),
        torch.cuda.max_memory_reserved() / (2 ** 20),
    )


def _generate_chunked(reader, prompts, max_new_tokens, max_bs, max_tokens_batch, chunk_size):
    """예약 풀 단편화 누적 방지를 위해 청크 단위로 생성하고 매 청크 후 캐시를 비운다."""
    outs_all, ptoks_all, secs_all = [], [], []
    for i in range(0, len(prompts), chunk_size):
        part = prompts[i:i + chunk_size]
        o, p, s = reader.generate(
            part, max_new_tokens=max_new_tokens, max_bs=max_bs, max_tokens_batch=max_tokens_batch
        )
        outs_all.extend(o)
        ptoks_all.extend(p)
        secs_all.extend(s)
        _cleanup_vram()
    return outs_all, ptoks_all, secs_all


def load_raw_if_complete(path, expected_qids):
    """저장된 .jsonl의 행 수 및 qid 집합이 완전 일치하면 디스크에서 복원."""
    if not os.path.exists(path):
        return None
    try:
        recs = E.load_jsonl(path)
    except Exception:
        return None
    if len(recs) != len(expected_qids):
        return None
    if {r.get("qid") for r in recs} != set(expected_qids):
        return None
    return recs


def load_p1b_raw_if_complete(path, expected_pairs):
    """P1b 체인 원응답 .jsonl이 (qid, chain_rank) 쌍 전체와 일치하면 복원."""
    if not os.path.exists(path):
        return None
    try:
        recs = E.load_jsonl(path)
    except Exception:
        return None
    if len(recs) != len(expected_pairs):
        return None
    if {(r.get("qid"), int(r.get("chain_rank", -1))) for r in recs} != set(expected_pairs):
        return None
    return recs


def _blocks_from_pool(paras, pool_idxs):
    blocks = []
    pid2pool = {}
    for k, pi in enumerate(pool_idxs):
        pid = "P%04d" % (k + 1)
        p = paras[int(pi)]
        blocks.append((pid, p["title"], p["text"]))
        pid2pool[pid] = int(pi)
    return blocks, pid2pool


def _score_p1a_record(q, ans_lenient, ans_strict, cites, pid2pool, pool_idxs, parsed, ptok, sec,
                      budget, passage_tokens, ret_sec):
    sc_l = M2.score_one(q, ans_lenient, cites, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)
    sc_s = M2.score_one(q, ans_strict, cites, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)
    return {
        "qid": q["qid"],
        "hop": int(q["hop"]),
        "comp": q["comp"],
        "cond": "p1a_w%d" % budget,
        "budget": int(budget),
        "passage_tokens": int(passage_tokens),
        "answer_pred": ans_lenient,
        "answer_strict": ans_strict,
        "em_strict": float(sc_s["em"]),
        "f1_strict": float(sc_s["f1"]),
        "citations": cites,
        "json_ok": bool(parsed),
        "gold": q["answer"],
        "active_prompt_tokens": int(ptok),
        "final_prompt_tokens": int(ptok),
        "attn_flops_proxy": int(ptok) ** 2,
        "theoretical_kv_mib": M2.kv_mib_from_tokens(ptok),
        "retrieval_seconds": float(ret_sec),
        "reader_seconds": float(sec),
        "total_seconds": float(ret_sec + sec),
        **sc_l,
    }


def run_p1a_subset(reader, ctx, qsel, chains_by_q, q0_sim_by_qi, ret_sec_per_q, budget, tag, mem_map=None):
    """P1a 단일 예산 W 실행 (체크포인트 존재 시 디스크 재사용)."""
    raw_path = "%s/%s.jsonl" % (RAW_DIR, tag)
    expected_qids = [ctx.qs[qi]["qid"] for qi in qsel]
    cached = load_raw_if_complete(raw_path, expected_qids)
    if cached is not None:
        summ = M3.score_and_aggregate(
            cached, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
            extra={"cond_tag": tag, "budget": budget, "reused_from_disk": True}
        )
        s3_log("P1a %s: reused_from_disk=True (n=%d)" % (tag, len(cached)))
        return cached, summ

    _reset_vram()
    t0 = time.time()
    max_bs, max_tok_batch = batch_cfg_for_budget(budget)
    prompts, prefills, pid_maps, pools, ptoks_list = [], [], [], [], []
    for qi in qsel:
        pool_idxs, pas_toks = DR.pack_unified_wm(ctx, qi, chains_by_q[qi], q0_sim_by_qi[qi], budget)
        blocks, pid2pool = _blocks_from_pool(ctx.paras, pool_idxs)
        pr, pf = W2.build_final_prompt(ctx.qs[qi]["question"], blocks)
        prompts.append(pr)
        prefills.append(pf)
        pid_maps.append(pid2pool)
        pools.append((pool_idxs, pas_toks))

    chunk_sz = 32 if budget >= 4096 else 64
    outs, ptoks, secs = _generate_chunked(
        reader, prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=max_bs,
        max_tokens_batch=max_tok_batch, chunk_size=chunk_sz
    )
    recs = []
    for k, qi in enumerate(qsel):
        q = ctx.qs[qi]
        pf = prefills[k]
        out = outs[k]
        ans_l, parsed_l = M3.extract_lenient_a(pf, out)
        ans_s, cites, _facts, parsed_s = W2.parse_final_output(pf, out)
        pool_idxs, pas_toks = pools[k]
        recs.append(_score_p1a_record(
            q, ans_l, ans_s, cites, pid_maps[k], pool_idxs, parsed_s or parsed_l,
            ptoks[k], secs[k], budget, pas_toks, ret_sec_per_q
        ))
    alloc, res = _read_vram()
    _cleanup_vram()
    E.write_jsonl(recs, raw_path)
    summ = M3.score_and_aggregate(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={"cond_tag": tag, "budget": budget, "wall_seconds": time.time() - t0, "reused_from_disk": False}
    )
    ov = summ["overall"]
    s3_log("P1a %s: n=%d F1=%.2f%% EM=%.2f%% alloc=%.1fMiB (%.1fs)" % (
        tag, ov["n"], ov["ans_f1"], ov["ans_em"], alloc, time.time() - t0))
    return recs, summ


def run_p1a_64k_with_gate(reader, ctx, n120_idx, chains_by_q, q0_sim_by_qi, ret_sec_per_q, mem_map=None):
    """64K 물리 안전 게이트(N=3 bs=1 < 28 GiB) 통과 시 N_120 전체 실행."""
    full_tag = "p1a_w64000_n120"
    full_path = "%s/%s.jsonl" % (RAW_DIR, full_tag)
    gate_json = S3P1_WORK + "/gate_64k.json"
    expected_qids = [ctx.qs[qi]["qid"] for qi in n120_idx]
    cached = load_raw_if_complete(full_path, expected_qids)
    if cached is not None:
        summ = M3.score_and_aggregate(
            cached, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
            extra={"cond_tag": full_tag, "budget": 64000, "reused_from_disk": True}
        )
        ginfo = E.jload(gate_json) if os.path.exists(gate_json) else {"passed": True, "reused_from_disk": True}
        return cached, summ, ginfo
    if os.path.exists(gate_json):
        prev_gate = E.jload(gate_json)
        if not prev_gate.get("passed"):
            return None, None, prev_gate

    # N=3 게이트: n120에서 2/3/4홉 각 1문항
    gate_idx = []
    for h in (2, 3, 4):
        for qi in n120_idx:
            if ctx.qs[qi]["hop"] == h:
                gate_idx.append(qi)
                break
    gate_tag = "p1a_w64000_gate3"
    oom = False
    gate_alloc = 0.0
    gate_res = 0.0
    gate_recs = None
    try:
        _reset_vram()
        gate_recs, gate_summ = run_p1a_subset(
            reader, ctx, gate_idx, chains_by_q, q0_sim_by_qi, ret_sec_per_q, 64000, gate_tag, mem_map=mem_map
        )
        gate_alloc = float(gate_summ.get("peak_allocated_mib") or 0.0)
        gate_res = float(gate_summ.get("peak_reserved_mib") or 0.0)
    except Exception as ex:
        if "out of memory" in str(ex).lower():
            oom = True
        else:
            raise
    finally:
        _cleanup_vram()

    passed = (not oom) and (gate_alloc < GATE_64K_MIB)
    gate_info = {
        "passed": bool(passed),
        "oom": bool(oom),
        "gate_qids": [ctx.qs[qi]["qid"] for qi in gate_idx],
        "peak_allocated_mib": gate_alloc,
        "peak_reserved_mib": gate_res,
        "threshold_mib": GATE_64K_MIB,
    }
    s3_log("64K 게이트 결과: passed=%s oom=%s alloc=%.1fMiB (한계 %.1fMiB)" % (
        passed, oom, gate_alloc, GATE_64K_MIB))
    E.jdump(gate_info, gate_json)
    if not passed:
        return None, None, gate_info

    rem_idx = [qi for qi in n120_idx if qi not in set(gate_idx)]
    rem_recs, _ = run_p1a_subset(
        reader, ctx, rem_idx, chains_by_q, q0_sim_by_qi, ret_sec_per_q, 64000, "p1a_w64000_rem117", mem_map=mem_map
    )
    by_qid = {r["qid"]: r for r in (gate_recs + rem_recs)}
    merged = [by_qid[ctx.qs[qi]["qid"]] for qi in n120_idx]
    E.write_jsonl(merged, full_path)
    summ = M3.score_and_aggregate(
        merged, mem_map=mem_map, peak_alloc_mib=gate_alloc, peak_res_mib=gate_res,
        extra={"cond_tag": full_tag, "budget": 64000, "reused_from_disk": False}
    )
    return merged, summ, gate_info


def run_p1b_chains(reader, ctx, all_idx, chains_by_q, ret_sec_per_q, mem_map=None):
    """P1b: K=4 빔 체인을 각각 독립 작업기억 슬롯(hop1->hop4)으로 1M n=600 판독 후 3종 투표."""
    chain_raw_path = RAW_DIR + "/p1b_chains_n600.jsonl"
    slot_meta = []
    expected_pairs = []
    for qi in all_idx:
        q = ctx.qs[qi]
        slots = DR.build_chain_slots(ctx, qi, chains_by_q[qi], K=4)
        for sl in slots:
            expected_pairs.append((q["qid"], int(sl["chain_rank"])))
            slot_meta.append((qi, sl))

    cached_chains = load_p1b_raw_if_complete(chain_raw_path, expected_pairs)
    if cached_chains is not None:
        s3_log("P1b chains: reused_from_disk=True (rows=%d)" % len(cached_chains))
        chain_recs = cached_chains
        alloc, res, wall = None, None, float(sum(r.get("reader_seconds", 0.0) for r in chain_recs))
    else:
        _reset_vram()
        t0 = time.time()
        prompts, prefills, pid_maps = [], [], []
        for qi, sl in slot_meta:
            pr, pf = P1B.build_p1b_prompt(ctx.qs[qi]["question"], sl["blocks"])
            prompts.append(pr)
            prefills.append(pf)
            pid_maps.append({pid: pi for (pid, _t, _x), pi in zip(sl["blocks"], sl["pool_idxs"])})

        outs, ptoks, secs = _generate_chunked(
            reader, prompts, max_new_tokens=MAX_NEW_TOKENS, max_bs=8,
            max_tokens_batch=12000, chunk_size=64
        )
        chain_recs = []
        for idx_row, (qi, sl) in enumerate(slot_meta):
            q = ctx.qs[qi]
            pf = prefills[idx_row]
            out = outs[idx_row]
            parsed = P1B.parse_p1b_output(pf, out, lenient_fn=M3.extract_lenient_a)
            sc = M2.score_one(
                q, parsed["answer"], parsed["citations"], pid_maps[idx_row],
                sl["pool_idxs"], opened_pool_idxs=sl["pool_idxs"]
            )
            chain_recs.append({
                "qid": q["qid"],
                "hop": int(q["hop"]),
                "comp": q["comp"],
                "chain_rank": int(sl["chain_rank"]),
                "beam_logprob": float(sl["beam_logprob"]),
                "pool_idxs": [int(x) for x in sl["pool_idxs"]],
                "passage_tokens": int(sl["passage_tokens"]),
                "answer_pred": parsed["answer"],
                "answer_strict": parsed["strict_answer"],
                "confidence": int(parsed["confidence"]),
                "citations": parsed["citations"],
                "json_ok": bool(parsed["json_ok"]),
                "active_prompt_tokens": int(ptoks[idx_row]),
                "attn_flops_proxy": int(ptoks[idx_row]) ** 2,
                "theoretical_kv_mib": M2.kv_mib_from_tokens(ptoks[idx_row]),
                "reader_seconds": float(secs[idx_row]),
                **sc,
            })
        alloc, res = _read_vram()
        _cleanup_vram()
        wall = time.time() - t0
        E.write_jsonl(chain_recs, chain_raw_path)

    # 문항별 K=4 체인 집계 (top1, vote_majority, vote_weighted + 불일치·독립성 진단)
    by_qid = {}
    for r in chain_recs:
        by_qid.setdefault(r["qid"], []).append(r)
    q_by_qid = {ctx.qs[qi]["qid"]: ctx.qs[qi] for qi in all_idx}

    agg_recs = {"p1b_top1_chain": [], "p1b_vote_majority": [], "p1b_vote_weighted": []}
    diag_list = []
    for qi in all_idx:
        q = ctx.qs[qi]
        c_list = sorted(by_qid[q["qid"]], key=lambda r: int(r["chain_rank"]))
        agg = M3.aggregate_p1b_chains(q, c_list)
        total_ptok = sum(int(r["active_prompt_tokens"]) for r in c_list)
        max_ptok = max(int(r["active_prompt_tokens"]) for r in c_list)
        flops_sum = sum(int(r["attn_flops_proxy"]) for r in c_list)
        read_sec_sum = sum(float(r["reader_seconds"]) for r in c_list)
        union_pool = sorted({pi for r in c_list for pi in r["pool_idxs"]})

        # 체인 간 문단 Jaccard 진단 (opus-peer #93)
        sets = [set(r["pool_idxs"]) for r in c_list]
        jaccards = []
        for a in range(len(sets)):
            for b in range(a + 1, len(sets)):
                u = len(sets[a] | sets[b])
                jaccards.append(len(sets[a] & sets[b]) / u if u else 1.0)
        mean_jaccard = float(np.mean(jaccards)) if jaccards else 1.0
        diag_list.append({
            "qid": q["qid"],
            "hop": int(q["hop"]),
            "disagreement": bool(agg["disagreement"]),
            "is_convergent": bool(agg["is_convergent"]),
            "mean_pair_jaccard": mean_jaccard,
            "unique_passages_4chains": len(union_pool),
            "top1_em": float(agg["p1b_top1_chain"]["em"]),
            "maj_em": float(agg["p1b_vote_majority"]["em"]),
        })

        for method_key in ("p1b_top1_chain", "p1b_vote_majority", "p1b_vote_weighted"):
            sub = agg[method_key]
            used_pools = union_pool if method_key != "p1b_top1_chain" else c_list[0]["pool_idxs"]
            sc = M2.score_one(q, sub["answer"], sub.get("citations", []), {}, used_pools, opened_pool_idxs=union_pool)
            rec = {
                "qid": q["qid"],
                "hop": int(q["hop"]),
                "comp": q["comp"],
                "cond": method_key,
                "answer_pred": sub["answer"],
                "json_ok": bool(all(r["json_ok"] for r in c_list) if method_key != "p1b_top1_chain" else c_list[0]["json_ok"]),
                "disagreement": bool(agg["disagreement"]),
                "is_convergent": bool(agg["is_convergent"]),
                "mean_pair_jaccard": mean_jaccard,
                "unique_passages_4chains": len(union_pool),
                "active_prompt_tokens": int(max_ptok),
                "total_prompt_tokens_4chains": int(total_ptok),
                "attn_flops_proxy": int(flops_sum if method_key != "p1b_top1_chain" else c_list[0]["attn_flops_proxy"]),
                "theoretical_kv_mib": M2.kv_mib_from_tokens(max_ptok),
                "retrieval_seconds": float(ret_sec_per_q),
                "reader_seconds": float(read_sec_sum if method_key != "p1b_top1_chain" else c_list[0]["reader_seconds"]),
                "total_seconds": float(ret_sec_per_q + (read_sec_sum if method_key != "p1b_top1_chain" else c_list[0]["reader_seconds"])),
                **sc,
            }
            agg_recs[method_key].append(rec)

    summaries = {}
    for method_key, rlist in agg_recs.items():
        E.write_jsonl(rlist, "%s/%s_n600.jsonl" % (RAW_DIR, method_key))
        summaries[method_key] = M3.score_and_aggregate(
            rlist, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
            extra={"cond_tag": method_key, "wall_seconds": wall}
        )

    conv = [d for d in diag_list if d["is_convergent"]]
    disc = [d for d in diag_list if not d["is_convergent"]]
    p1b_diag = {
        "n": len(diag_list),
        "disagreement_rate": float(np.mean([d["disagreement"] for d in diag_list])) * 100.0,
        "convergent_rate_ge3of4": float(np.mean([d["is_convergent"] for d in diag_list])) * 100.0,
        "mean_pair_jaccard": float(np.mean([d["mean_pair_jaccard"] for d in diag_list])),
        "mean_unique_passages_4chains": float(np.mean([d["unique_passages_4chains"] for d in diag_list])),
        "convergent_maj_em": float(np.mean([d["maj_em"] for d in conv])) * 100.0 if conv else 0.0,
        "non_convergent_maj_em": float(np.mean([d["maj_em"] for d in disc])) * 100.0 if disc else 0.0,
        "p3_refutation_gate_ge_15pct": float(np.mean([d["disagreement"] for d in diag_list])) * 100.0 >= 15.0,
    }
    return agg_recs, summaries, p1b_diag


def _load_s2_mem_map():
    """S2 closed_book_none.jsonl에서 non_memorized 식별 맵 로드(읽기 전용, 없으면 None)."""
    cb_path = E.D_ROOT + "/working_memory_s2/final/raw/closed_book_none.jsonl"
    if not os.path.exists(cb_path):
        return None
    recs = E.load_jsonl(cb_path)
    return {r["qid"]: float(r["em"]) for r in recs}


def _load_s2_wm2k_ref():
    p = E.D_ROOT + "/working_memory_s2/final/raw/wm_2k_batch_1m.jsonl"
    if not os.path.exists(p):
        return None
    return E.load_jsonl(p)


def build_final_summary(ctx, n120_idx, all_idx, p1a_n120, p1a_n600, p1b_recs, p1b_sums, p1b_diag,
                        gate_64k, cache_sec, mem_map):
    q120 = [ctx.qs[i] for i in n120_idx]
    q600 = [ctx.qs[i] for i in all_idx]

    # W* 정의 (opus-peer #93): 최대 F1에서 1%p 이내인 가장 작은 W
    curve_n120 = {w: p1a_n120[w]["summary"]["overall"]["ans_f1"] for w in sorted(p1a_n120)}
    max_w_n120 = max(curve_n120, key=lambda w: curve_n120[w])
    max_f1_n120 = curve_n120[max_w_n120]
    w_star_n120 = min(w for w, f1 in curve_n120.items() if f1 >= max_f1_n120 - 1.0)

    inv_u = None
    if 32000 in p1a_n120 and max_w_n120 != 32000:
        inv_u = M3.bootstrap_vs(p1a_n120[32000]["recs"], p1a_n120[max_w_n120]["recs"], q120, metric="f1")
        inv_u["inverse_u_confirmed"] = bool(inv_u["ci95"][1] < 0.0)

    w_star_n600 = None
    if p1a_n600:
        curve_n600 = {w: p1a_n600[w]["summary"]["overall"]["ans_f1"] for w in sorted(p1a_n600)}
        max_f1_600 = max(curve_n600.values())
        w_star_n600 = min(w for w, f1 in curve_n600.items() if f1 >= max_f1_600 - 1.0)

    comparisons = {}
    if p1b_recs and 2048 in p1a_n600:
        # 주 비교 (n=600): p1b_vote_majority(주 지표) vs p1a_w2048(주 대조)
        for mk in ("p1b_vote_majority", "p1b_top1_chain", "p1b_vote_weighted"):
            d600 = M3.bootstrap_vs(p1b_recs[mk], p1a_n600[2048]["recs"], q600, metric="f1")
            d600["criterion_ge_3pp_and_ci_gt_0"] = bool(d600["diff_pp"] >= 3.0 and d600["ci_lower_gt_0"])
            comparisons[f"{mk}_vs_p1a_w2048_n600"] = d600
        # P1b vs P1a W_peak (N_120 보수적 대조)
        comparisons["p1b_vote_majority_vs_p1a_wpeak_n120"] = M3.bootstrap_vs(
            p1b_recs["p1b_vote_majority"], p1a_n120[max_w_n120]["recs"], q120, metric="f1"
        )
        # 참고 비교 vs S2 wm_2k_batch|1m (규격 상이: 192토큰)
        s2_ref = _load_s2_wm2k_ref()
        if s2_ref:
            comparisons["p1b_vote_majority_vs_s2_wm2k_ref_n600"] = M3.bootstrap_vs(
                p1b_recs["p1b_vote_majority"], s2_ref, q600, metric="f1"
            )

    maj_key = "p1b_vote_majority_vs_p1a_w2048_n600"
    st_est = bool(comparisons[maj_key]["criterion_ge_3pp_and_ci_gt_0"]) if maj_key in comparisons else None
    return {
        "spec": "SPRINT3_P1_SPEC.ko.md v1.1",
        "curve_title": "MDR 체인 + 질문 유사도(q0_sim) 보충 곡선",
        "mdr_cache_seconds": cache_sec,
        "gate_64k": gate_64k,
        "w_star_n120": int(w_star_n120),
        "w_peak_n120": int(max_w_n120),
        "inverse_u_32k_vs_wpeak": inv_u,
        "w_star_n600_le8k": int(w_star_n600) if w_star_n600 is not None else None,
        "spatial_to_temporal_established": st_est,
        "p1a_n120": {str(w): v["summary"] for w, v in sorted(p1a_n120.items())},
        "p1a_n600": {str(w): v["summary"] for w, v in sorted(p1a_n600.items())},
        "p1b": p1b_sums,
        "p1b_diagnostics": p1b_diag,
        "comparisons": comparisons,
        "has_non_memorized_map": mem_map is not None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["p1a_n120", "p1a_aux600", "p1b", "all"], default="all")
    args = ap.parse_args()

    assert "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), \
        "expandable_segments 설정이 남아 있음"

    t_all = time.time()
    ctx, n120_idx, all_idx = DR.load_s3p1_ctx()
    mem_map = _load_s2_mem_map()

    cache_path = CACHE_DIR + "/mdr_1m_cache.pkl"
    t_c0 = time.time()
    mdr_cache = DR.precompute_1m_mdr(ctx, all_idx, cache_path=cache_path)
    cache_sec = time.time() - t_c0
    chains_by_q = mdr_cache["chains_by_q"]
    q0_sim_by_qi = mdr_cache["q0_sim_by_qi"]
    ret_sec_per_q = float(mdr_cache.get("ret_sec_per_q", 0.01))

    reader = P2.QwenReader()
    try:
        p1a_n120 = {}
        p1a_n600 = {}
        p1b_recs, p1b_sums, p1b_diag = None, None, None
        gate_64k = None

        if args.stage in ("p1a_n120", "p1a_aux600", "all"):
            for w in P1A_BUDGETS_N120:
                recs, summ = run_p1a_subset(
                    reader, ctx, n120_idx, chains_by_q, q0_sim_by_qi, ret_sec_per_q,
                    w, "p1a_w%d_n120" % w, mem_map=mem_map
                )
                p1a_n120[w] = {"recs": recs, "summary": summ}
            if args.stage in ("p1a_n120", "all"):
                r64, s64, gate_64k = run_p1a_64k_with_gate(
                    reader, ctx, n120_idx, chains_by_q, q0_sim_by_qi, ret_sec_per_q, mem_map=mem_map
                )
                if r64 is not None:
                    p1a_n120[64000] = {"recs": r64, "summary": s64}

        if args.stage in ("p1a_aux600", "all"):
            n120_set = set(n120_idx)
            aux480_idx = [qi for qi in all_idx if qi not in n120_set]
            for w in P1A_BUDGETS_AUX600:
                merged_path = "%s/p1a_w%d_n600.jsonl" % (RAW_DIR, w)
                cached600 = load_raw_if_complete(merged_path, [ctx.qs[qi]["qid"] for qi in all_idx])
                if cached600 is not None:
                    s600 = M3.score_and_aggregate(
                        cached600, mem_map=mem_map, peak_alloc_mib=None, peak_res_mib=None,
                        extra={"cond_tag": "p1a_w%d_n600" % w, "budget": w, "reused_from_disk": True}
                    )
                    p1a_n600[w] = {"recs": cached600, "summary": s600}
                    continue
                r_aux, _ = run_p1a_subset(
                    reader, ctx, aux480_idx, chains_by_q, q0_sim_by_qi, ret_sec_per_q,
                    w, "p1a_w%d_aux480" % w, mem_map=mem_map
                )
                by_qid = {r["qid"]: r for r in (p1a_n120[w]["recs"] + r_aux)}
                merged = [by_qid[ctx.qs[qi]["qid"]] for qi in all_idx]
                E.write_jsonl(merged, merged_path)
                s600 = M3.score_and_aggregate(
                    merged, mem_map=mem_map,
                    peak_alloc_mib=p1a_n120[w]["summary"].get("peak_allocated_mib"),
                    peak_res_mib=p1a_n120[w]["summary"].get("peak_reserved_mib"),
                    extra={"cond_tag": "p1a_w%d_n600" % w, "budget": w}
                )
                p1a_n600[w] = {"recs": merged, "summary": s600}

        if args.stage in ("p1b", "all"):
            p1b_recs, p1b_sums, p1b_diag = run_p1b_chains(
                reader, ctx, all_idx, chains_by_q, ret_sec_per_q, mem_map=mem_map
            )

        if args.stage == "all":
            final_res = build_final_summary(
                ctx, n120_idx, all_idx, p1a_n120, p1a_n600, p1b_recs, p1b_sums, p1b_diag,
                gate_64k, cache_sec, mem_map
            )
            final_res["total_wall_seconds"] = time.time() - t_all
            E.jdump(final_res, S3P1_WORK + "/FINAL_P1_RESULT.json")
            E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, S3P1_WORK + "/p1_done.json")
            s3_log("Sprint 3 P1 완료 (%.1fs)" % (time.time() - t_all))
    finally:
        reader.close()
        _cleanup_vram()
    print("OK; GPU 프로세스:", E.gpu_compute_procs())


if __name__ == "__main__":
    main()
