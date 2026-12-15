"""Sprint 2 사전 선언 확증 증설: full_32k_nested|32k 잔여 aux480 -> n=600 (53성분) 완전 짝 비교.

- S2 기존 봉인 파일(${SLPM_ARCHIVE_ROOT:-./data}/working_memory_s2/final/*)은 읽기 전용으로만 참조한다.
- 출력 경로: ${SLPM_ARCHIVE_ROOT:-./data}/working_memory_s2/confirm_32k_n600/ (raw/, logs/).
- Windows WDDM 안전 규약: expandable_segments 제거·단언, bs=1, 30문항(16청크)마다 gc.collect() + empty_cache() + 증분 저장.
- 단일 생성(max_new_tokens=256)에서 접두 [:192] 토큰으로 정확한 S2 192토큰 규격과 256토큰 미절단 민감도를 동시 산출한다.

CLI:
  python s2_confirm_32k_n600.py --cpu-check  (GPU 미사용, 분할/청크/Lenient-A/참조 정합 검증)
  python s2_confirm_32k_n600.py --smoke      (probe_dev 2문항, 192 vs 256 그리디 접두 0토큰 차 단언 & VRAM < 18 GiB)
  python s2_confirm_32k_n600.py --run        (holdout aux480 증분 실행 + N_120 병합 n=600 53성분 부트스트랩/Holm 확증)
"""
import argparse
import gc
import json
import os
import re
import sys
import time

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
assert "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), \
    "PYTORCH_CUDA_ALLOC_CONF 에 expandable_segments 가 남아 있음"

S2_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if S2_CODE_DIR not in sys.path:
    sys.path.insert(0, S2_CODE_DIR)
if sys.path[0].replace("\\", "/") != S2_CODE_DIR:
    sys.path.remove(S2_CODE_DIR)
    sys.path.insert(0, S2_CODE_DIR)

import numpy as np
import torch

import env_setup as E
import s2_data as D
import s2_metrics as M
import s2_reader as P
import s2_wm as W

OUT_DIR = E.WORK_D + "/confirm_32k_n600"
RAW_OUT = OUT_DIR + "/raw"
LOG_OUT = OUT_DIR + "/logs"
for _d in (OUT_DIR, RAW_OUT, LOG_OUT):
    os.makedirs(_d, exist_ok=True)

CHUNK_SIZE = 30
GEN_TOKENS_192 = 192
GEN_TOKENS_256 = 256
N120_HOPS = {2: 30, 3: 50, 4: 40}
N120_SALT = "s2_32k_sub"


def clog(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    try:
        with open(LOG_OUT + "/confirm_32k.log", "a", encoding="utf8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def extract_lenient_a(prefill, gen_text):
    """FORMAT_AUDIT Lenient-A 균일 관대 답 추출기(정답 비참조). 반환 (answer, json_ok)."""
    s = str(prefill) + str(gen_text)
    obj = W._extract_first_json_obj(s)
    if isinstance(obj, dict) and "answer" in obj:
        return str(obj.get("answer", "")).strip(), True
    m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\\n])*)', s)
    if m:
        raw = m.group(1)
        while raw.endswith("\\") and not raw.endswith("\\\\"):
            raw = raw[:-1]
        try:
            ans = json.loads('"' + raw + '"')
        except Exception:
            ans = raw.replace('\\"', '"').replace("\\\\", "\\")
        return ans.strip(), False
    m = re.search(r'"answer"\s*:\s*\'([^\'\n]*)', s)
    if m:
        return m.group(1).strip(), False
    m = re.search(r'"answer"\s*:\s*([^,\}\]\n"\']+)', s)
    if m:
        return m.group(1).strip(), False
    m = re.search(r"(?i)\banswer\s*:\s*([^\n]+)", s)
    if m:
        return m.group(1).strip().strip('"').strip("'"), False
    return "", False


@torch.no_grad()
def generate_one_return_ids(reader, prompt, max_new_tokens):
    """S2 QwenReader(bs=1, do_sample=False, logits_to_keep=1) 동일 규약으로 원시 생성 토큰 ID 반환."""
    ids = reader.tok(prompt, add_special_tokens=False)["input_ids"]
    L = len(ids)
    ids_dev = torch.tensor([ids], dtype=torch.long, device=reader.device)
    mask_dev = torch.ones_like(ids_dev)
    if str(reader.device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    g = reader.model.generate(
        input_ids=ids_dev,
        attention_mask=mask_dev,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        logits_to_keep=1,
        pad_token_id=reader.tok.pad_token_id,
        eos_token_id=[151645, 151643],
    )
    if str(reader.device).startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.time() - t0
    gen_ids = [int(x) for x in g[0, L:].tolist()]
    del g, ids_dev, mask_dev
    return gen_ids, L, float(dt)


def _strip_to_s2_record(dual_rec):
    """dual 레코드에서 S2 full_32k_nested_32k.jsonl 과 100% 동일한 192토큰 규격 레코드 추출."""
    keys = (
        "qid", "hop", "comp", "cond", "scale", "answer_pred", "citations", "json_ok",
        "gold", "raw", "active_prompt_tokens", "final_prompt_tokens",
        "retrieval_seconds", "intermediate_seconds", "reader_seconds", "total_seconds",
        "em", "f1", "sup_em", "sup_f1", "sup_prec", "sup_rec", "joint_em",
        "active_wm_sup_rec", "active_wm_sup_prec", "active_wm_complete",
        "opened_sup_rec", "opened_complete",
    )
    return {k: dual_rec[k] for k in keys}


def _build_dual_record(q, pf, gen_ids, ptok, sec, pid2pool, pool_idxs, tok):
    """단일 256토큰 생성 ID에서 192토큰(S2 정확 규격)과 256토큰 민감도 필드를 동시 산출."""
    txt192 = tok.decode(gen_ids[:GEN_TOKENS_192], skip_special_tokens=True)
    txt256 = tok.decode(gen_ids[:GEN_TOKENS_256], skip_special_tokens=True)

    ans192, cites192, _f192, ok192 = W.parse_final_output(pf, txt192)
    ans192_l, _ = extract_lenient_a(pf, txt192)
    sc192 = M.score_one(q, ans192, cites192, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)
    sc192_l = M.score_one(q, ans192_l, cites192, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)

    ans256, cites256, _f256, ok256 = W.parse_final_output(pf, txt256)
    ans256_l, _ = extract_lenient_a(pf, txt256)
    sc256 = M.score_one(q, ans256, cites256, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)
    sc256_l = M.score_one(q, ans256_l, cites256, pid2pool, pool_idxs, opened_pool_idxs=pool_idxs)

    return {
        # --- S2 192토큰 규격 기본 필드 ---
        "qid": q["qid"],
        "hop": int(q["hop"]),
        "comp": q["comp"],
        "cond": "full_32k_nested",
        "scale": "32k",
        "answer_pred": ans192,
        "citations": cites192,
        "json_ok": bool(ok192),
        "gold": q["answer"],
        "raw": pf + txt192,
        "active_prompt_tokens": int(ptok),
        "final_prompt_tokens": int(ptok),
        "retrieval_seconds": 0.0,
        "intermediate_seconds": 0.0,
        "reader_seconds": float(sec),
        "total_seconds": float(sec),
        **sc192,
        # --- 192 Lenient-A 및 256토큰 미절단 민감도 비교 필드 ---
        "gen_len_tokens": int(len(gen_ids)),
        "truncated_at_192": bool(len(gen_ids) > GEN_TOKENS_192),
        "answer_lenient_192": ans192_l,
        "em_lenient_192": float(sc192_l["em"]),
        "f1_lenient_192": float(sc192_l["f1"]),
        "answer_256": ans256,
        "answer_lenient_256": ans256_l,
        "citations_256": cites256,
        "json_ok_256": bool(ok256),
        "em_256": float(sc256["em"]),
        "f1_256": float(sc256["f1"]),
        "em_lenient_256": float(sc256_l["em"]),
        "f1_lenient_256": float(sc256_l["f1"]),
        "sup_rec_256": float(sc256["sup_rec"]),
        "sup_f1_256": float(sc256["sup_f1"]),
        "raw_256": pf + txt256,
    }


def _compute_slice_bootstraps(rec_map_a, rec_map_b, q600, mem_map):
    q_nm = [q for q in q600 if mem_map.get(q["qid"], 0.0) < 1.0]
    q_34 = [q for q in q600 if q["hop"] in (3, 4)]
    out = {
        "overall_f1": M.paired_diff_from_maps(rec_map_a, rec_map_b, q600, metric="f1", n_boot=10000),
        "overall_em": M.paired_diff_from_maps(rec_map_a, rec_map_b, q600, metric="em", n_boot=10000),
        "overall_sup_rec": M.paired_diff_from_maps(rec_map_a, rec_map_b, q600, metric="sup_rec", n_boot=10000),
        "non_memorized_f1": M.paired_diff_from_maps(rec_map_a, rec_map_b, q_nm, metric="f1", n_boot=10000),
        "non_memorized_em": M.paired_diff_from_maps(rec_map_a, rec_map_b, q_nm, metric="em", n_boot=10000),
        "hop34_f1": M.paired_diff_from_maps(rec_map_a, rec_map_b, q_34, metric="f1", n_boot=10000),
        "by_hop_f1": {},
    }
    out["overall_f1"]["criterion_ge_5pp_and_ci_gt_0"] = bool(
        out["overall_f1"]["diff_pp"] >= 5.0 and out["overall_f1"]["ci_lower_gt_0"]
    )
    for h in (2, 3, 4):
        qh = [q for q in q600 if q["hop"] == h]
        if qh:
            out["by_hop_f1"][str(h)] = M.paired_diff_from_maps(rec_map_a, rec_map_b, qh, metric="f1", n_boot=10000)
    return out


# ------------------------------ --smoke (probe_dev 2문항) ------------------------------
def run_smoke():
    clog("=== --smoke 시작 (probe_dev 2문항, allow_holdout=False) ===")
    qs, paras, sub = D.load_ds("probe", allow_holdout=False)
    ctx = D.S2Ctx("probe", qs, paras, sub)
    smoke_idx = D.stratified_indices(qs, {2: 1, 4: 1}, salt="s2_confirm_smoke")
    assert len(smoke_idx) == 2

    reader = P.QwenReader()
    P._reset_vram()
    items = []
    try:
        for qi in smoke_idx:
            q = ctx.qs[qi]
            pool_idxs = ctx.subpool_32k_indices(qi)
            blocks, pid2pool = P._blocks_from_pool(ctx.paras, pool_idxs)
            pr, pf = W.build_final_prompt(q["question"], blocks)

            gen_192_ids, ptok192, dt192 = generate_one_return_ids(reader, pr, GEN_TOKENS_192)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gen_256_ids, ptok256, dt256 = generate_one_return_ids(reader, pr, GEN_TOKENS_256)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            assert ptok192 == ptok256
            prefix_match = (gen_256_ids[:len(gen_192_ids)] == gen_192_ids)
            diff_pos = [i for i, (a, b) in enumerate(zip(gen_192_ids, gen_256_ids[:len(gen_192_ids)])) if a != b]
            assert prefix_match and not diff_pos, "그리디 접두 불일치: qid=%s diff_pos=%s" % (q["qid"], diff_pos[:5])

            dual = _build_dual_record(q, pf, gen_256_ids, ptok256, dt256, pid2pool, pool_idxs, reader.tok)
            items.append({
                "qid": q["qid"], "hop": int(q["hop"]), "prompt_tokens": int(ptok256),
                "len_192_ids": len(gen_192_ids), "len_256_ids": len(gen_256_ids),
                "greedy_prefix_exact_match": True, "diff_tokens": 0,
                "sec_192": dt192, "sec_256": dt256,
                "json_ok_192": dual["json_ok"], "json_ok_256": dual["json_ok_256"],
                "f1_192": dual["f1"], "f1_256": dual["f1_256"],
            })
            clog("[smoke] qid=%s hop=%d ptok=%d len192=%d len256=%d prefix_diff=0 dt256=%.2fs" % (
                q["qid"], q["hop"], ptok256, len(gen_192_ids), len(gen_256_ids), dt256))

        alloc, res = P._read_vram()
        assert alloc < 18000.0, "peak_allocated_mib 초과: %.1f >= 18000" % alloc
    finally:
        reader.close()
        P._cleanup_vram()

    out = {
        "status": "SMOKE_OK",
        "probe_smoke_items": items,
        "peak_allocated_mib": float(alloc),
        "peak_reserved_mib": float(res),
        "threshold_mib": 18000.0,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    E.jdump(out, OUT_DIR + "/smoke_confirm.json")
    clog("SMOKE_OK (peak_alloc=%.1f MiB, peak_res=%.1f MiB)" % (alloc, res))
    print("SMOKE_OK", flush=True)


# ------------------------------ --run (holdout aux480 -> n=600) ------------------------------
def run_confirm():
    t_all = time.time()
    clog("=== --run 시작 (holdout_eval full_32k_nested|32k aux480 -> n=600 확증) ===")
    qs, paras, sub = D.load_ds("hold", allow_holdout=True)
    ctx = D.S2Ctx("hold", qs, paras, sub)
    n120_idx = D.stratified_indices(qs, N120_HOPS, salt=N120_SALT)
    n120_set = set(n120_idx)
    aux480_idx = [i for i in range(len(qs)) if i not in n120_set]
    assert len(n120_idx) == 120 and len(aux480_idx) == 480 and len(n120_set | set(aux480_idx)) == 600

    # 봉인된 S2 N_120 원레코드 읽기 전용 로드 및 일치 검증
    s2_n120_path = E.FINAL_DIR + "/raw/full_32k_nested_32k.jsonl"
    n120_recs = E.load_jsonl(s2_n120_path)
    expected_n120_qids = [qs[i]["qid"] for i in n120_idx]
    assert len(n120_recs) == 120 and {r["qid"] for r in n120_recs} == set(expected_n120_qids), \
        "S2 N_120 full_32k_nested_32k.jsonl qid 불일치"

    dual_path = RAW_OUT + "/full_32k_nested_32k_aux480_dual.jsonl"
    done_by_qid = {}
    if os.path.exists(dual_path):
        for r in E.load_jsonl(dual_path):
            done_by_qid[r["qid"]] = r
        clog("[resume] 기존 aux480_dual.jsonl 에서 %d/480건 복원" % len(done_by_qid))

    todo_idx = [qi for qi in aux480_idx if qs[qi]["qid"] not in done_by_qid]
    peak_alloc_max = 0.0
    peak_res_max = 0.0

    if todo_idx:
        reader = P.QwenReader()
        try:
            n_chunks = (len(todo_idx) + CHUNK_SIZE - 1) // CHUNK_SIZE
            for ci in range(n_chunks):
                chunk = todo_idx[ci * CHUNK_SIZE:(ci + 1) * CHUNK_SIZE]
                P._reset_vram()
                t_c = time.time()
                chunk_recs = []
                for qi in chunk:
                    q = ctx.qs[qi]
                    pool_idxs = ctx.subpool_32k_indices(qi)
                    blocks, pid2pool = P._blocks_from_pool(ctx.paras, pool_idxs)
                    pr, pf = W.build_final_prompt(q["question"], blocks)
                    gen_ids, ptok, dt = generate_one_return_ids(reader, pr, GEN_TOKENS_256)
                    rec = _build_dual_record(q, pf, gen_ids, ptok, dt, pid2pool, pool_idxs, reader.tok)
                    chunk_recs.append(rec)
                    done_by_qid[q["qid"]] = rec

                alloc, res = P._read_vram()
                peak_alloc_max = max(peak_alloc_max, alloc)
                peak_res_max = max(peak_res_max, res)

                # 증분 디스크 저장 (JSONL append) + 매 청크 VRAM 정리
                with open(dual_path, "a", encoding="utf8") as f:
                    for r in chunk_recs:
                        f.write(json.dumps(r, ensure_ascii=False, default=E._json_default) + "\n")
                P._cleanup_vram()

                clog("[chunk %d/%d] 완료=%d/480 (+%d건 %.1fs) chunk_f1_192=%.2f%% chunk_f1_256=%.2f%% alloc=%.1fMiB res=%.1fMiB" % (
                    ci + 1, n_chunks, len(done_by_qid), len(chunk_recs), time.time() - t_c,
                    float(np.mean([r["f1"] for r in chunk_recs])) * 100.0,
                    float(np.mean([r["f1_256"] for r in chunk_recs])) * 100.0,
                    alloc, res,
                ))
        finally:
            reader.close()
            P._cleanup_vram()

    # aux480 순서 정규화 재저장 (중복 방지)
    aux480_dual = [done_by_qid[qs[qi]["qid"]] for qi in aux480_idx]
    assert len(aux480_dual) == 480
    E.write_jsonl(aux480_dual, dual_path)

    # N_120 원레코드 + aux480 192토큰 규격 레코드 병합 (holdout_eval 0..599 원래 순서)
    by_qid_192 = {r["qid"]: r for r in n120_recs}
    for r in aux480_dual:
        by_qid_192[r["qid"]] = _strip_to_s2_record(r)
    merged_600 = [by_qid_192[q["qid"]] for q in qs]
    assert len(merged_600) == 600 and [r["qid"] for r in merged_600] == [q["qid"] for q in qs]
    n600_path = RAW_OUT + "/full_32k_nested_32k_n600.jsonl"
    E.write_jsonl(merged_600, n600_path)

    # S2 봉인 대조군 읽기 전용 로드
    cb_recs = E.load_jsonl(E.FINAL_DIR + "/raw/closed_book_none.jsonl")
    mem_map = {r["qid"]: float(r["em"]) for r in cb_recs}
    ref_files = {
        "gold_only": E.FINAL_DIR + "/raw/gold_only_none.jsonl",
        "wm_2k_batch_32k": E.FINAL_DIR + "/raw/wm_2k_batch_32k.jsonl",
        "wm_select_reread_32k": E.FINAL_DIR + "/raw/wm_select_reread_32k.jsonl",
        "wm_iter_evict_32k": E.FINAL_DIR + "/raw/wm_iter_evict_32k.jsonl",
        "wm_active_route_32k": E.FINAL_DIR + "/raw/wm_active_route_32k.jsonl",
        "wm_iter_evict_1m": E.FINAL_DIR + "/raw/wm_iter_evict_1m.jsonl",
        "rag_32k_mdr_1m": E.FINAL_DIR + "/raw/rag_32k_mdr_1m.jsonl",
    }
    ref_maps = {k: {r["qid"]: r for r in E.load_jsonl(p)} for k, p in ref_files.items()}
    full32k_map = {r["qid"]: r for r in merged_600}

    q600 = list(qs)
    q120 = [qs[i] for i in n120_idx]
    q480 = [qs[i] for i in aux480_idx]

    # 1) full_32k_nested 집계 (n=600, n=120, aux480)
    full_32k_n600_summ = M.aggregate_records(
        merged_600, mem_map=mem_map, peak_alloc_mib=peak_alloc_max or None, peak_res_mib=peak_res_max or None,
        extra={"cond": "full_32k_nested", "scale": "32k", "n_source_n120": 120, "n_source_aux480": 480},
    )
    full_32k_n120_summ = M.aggregate_records(n120_recs, mem_map=mem_map)
    full_32k_aux480_summ = M.aggregate_records([_strip_to_s2_record(r) for r in aux480_dual], mem_map=mem_map)

    # 2) H2-1 53성분(n=600) 완전 짝 비교 & 2쌍 주검정 Holm-Bonferroni 재산출
    comps_32k_n600 = {}
    for label, ref_k in (
        ("32k_iv_vs_i_n600", "wm_iter_evict_32k"),
        ("32k_iii_vs_i_n600", "wm_2k_batch_32k"),
        ("32k_ivb_vs_i_n600", "wm_select_reread_32k"),
        ("32k_v_vs_i_n600", "wm_active_route_32k"),
        ("32k_gold_vs_i_n600", "gold_only"),
    ):
        comps_32k_n600[label] = _compute_slice_bootstraps(ref_maps[ref_k], full32k_map, q600, mem_map)

    # S2 주검정 2쌍 (32k_iv_vs_i on n=600, 1m_iv_vs_ii on n=120) Holm-Bonferroni 재산출
    d_1m_iv_vs_ii = M.paired_diff_from_maps(ref_maps["wm_iter_evict_1m"], ref_maps["rag_32k_mdr_1m"], q120, metric="f1", n_boot=10000)
    d_1m_iv_vs_ii["criterion_ge_5pp_and_ci_gt_0"] = bool(d_1m_iv_vs_ii["diff_pp"] >= 5.0 and d_1m_iv_vs_ii["ci_lower_gt_0"])
    holm_2pair = M.holm_bonferroni(
        [comps_32k_n600["32k_iv_vs_i_n600"]["overall_f1"]["p_boot_one_sided"], d_1m_iv_vs_ii["p_boot_one_sided"]],
        alpha=0.05,
    )
    h2_1_holm = {
        "32k_iv_vs_i_n600": {
            "overall_f1": comps_32k_n600["32k_iv_vs_i_n600"]["overall_f1"],
            "holm_bonferroni": holm_2pair[0],
        },
        "1m_iv_vs_ii_n120": {
            "overall_f1": d_1m_iv_vs_ii,
            "holm_bonferroni": holm_2pair[1],
        },
    }

    # 3) aux480 (n=480) 192-tok vs 256-tok 미절단 민감도 비교
    a_192 = [float(r["f1"]) for r in aux480_dual]
    a_256 = [float(r["f1_256"]) for r in aux480_dual]
    a_192_l = [float(r["f1_lenient_192"]) for r in aux480_dual]
    a_256_l = [float(r["f1_lenient_256"]) for r in aux480_dual]
    c480 = [q["comp"] for q in q480]
    sens_480 = {
        "n": 480,
        "truncated_at_192_count": int(sum(1 for r in aux480_dual if r["truncated_at_192"])),
        "truncated_at_192_pct": float(np.mean([r["truncated_at_192"] for r in aux480_dual])) * 100.0,
        "json_ok_192_pct": float(np.mean([r["json_ok"] for r in aux480_dual])) * 100.0,
        "json_ok_256_pct": float(np.mean([r["json_ok_256"] for r in aux480_dual])) * 100.0,
        "f1_192": float(np.mean(a_192)) * 100.0,
        "f1_256": float(np.mean(a_256)) * 100.0,
        "f1_lenient_192": float(np.mean(a_192_l)) * 100.0,
        "f1_lenient_256": float(np.mean(a_256_l)) * 100.0,
        "em_192": float(np.mean([r["em"] for r in aux480_dual])) * 100.0,
        "em_256": float(np.mean([r["em_256"] for r in aux480_dual])) * 100.0,
        "em_lenient_192": float(np.mean([r["em_lenient_192"] for r in aux480_dual])) * 100.0,
        "em_lenient_256": float(np.mean([r["em_lenient_256"] for r in aux480_dual])) * 100.0,
        "sup_rec_192": float(np.mean([r["sup_rec"] for r in aux480_dual])) * 100.0,
        "sup_rec_256": float(np.mean([r["sup_rec_256"] for r in aux480_dual])) * 100.0,
        "boot_f1_256_minus_192": M.cluster_bootstrap_diff(a_256, a_192, c480, n_boot=10000),
        "boot_f1_lenient_256_minus_192": M.cluster_bootstrap_diff(a_256_l, a_192_l, c480, n_boot=10000),
    }

    result = {
        "spec": "SPRINT3_P1_SPEC.ko.md §3.2 사전 선언 확증 (full_32k_nested|32k n=600)",
        "seed": E.SEED,
        "source_s2_n120_path": s2_n120_path,
        "source_s2_n120_sha256": E.sha256_file(s2_n120_path),
        "n_total": 600,
        "n_120": 120,
        "n_aux480": 480,
        "full_32k_nested_n600": full_32k_n600_summ,
        "full_32k_nested_n120_ref": full_32k_n120_summ,
        "full_32k_nested_aux480": full_32k_aux480_summ,
        "H2_1_holm_2pair_confirmed": h2_1_holm,
        "comparisons_32k_n600": comps_32k_n600,
        "sensitivity_192_vs_256_aux480": sens_480,
        "peak_allocated_mib": float(peak_alloc_max),
        "peak_reserved_mib": float(peak_res_max),
        "wall_seconds": time.time() - t_all,
        "output_files_sha256": {
            "full_32k_nested_32k_aux480_dual.jsonl": E.sha256_file(dual_path),
            "full_32k_nested_32k_n600.jsonl": E.sha256_file(n600_path),
        },
    }
    res_path = OUT_DIR + "/CONFIRM_32K_N600_RESULT.json"
    E.jdump(result, res_path)
    done_path = OUT_DIR + "/confirm_done.json"
    E.jdump({
        "done": True,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "result_sha256": E.sha256_file(res_path),
        "n600_sha256": result["output_files_sha256"]["full_32k_nested_32k_n600.jsonl"],
    }, done_path)

    iv_i = comps_32k_n600["32k_iv_vs_i_n600"]["overall_f1"]
    iii_i = comps_32k_n600["32k_iii_vs_i_n600"]["overall_f1"]
    clog("=== 확증 완료 (%.1fs): full_32k(n=600) F1=%.2f%% | ④vs① %+.2f%%p CI[%.2f,%.2f] holm_p=%.4f | ③vs① %+.2f%%p | aux480 192->256 %.2f->%.2f%% ===" % (
        time.time() - t_all, full_32k_n600_summ["overall"]["ans_f1"],
        iv_i["diff_pp"], iv_i["ci95"][0], iv_i["ci95"][1], holm_2pair[0]["p_adj"],
        iii_i["diff_pp"], sens_480["f1_192"], sens_480["f1_256"],
    ))
    return result


# ------------------------------ --cpu-check (GPU 미사용 검증) ------------------------------
def run_cpu_check():
    fails = []

    def chk(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:240] if detail != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    chk("expandable_segments 미설정", "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))

    # holdout qid 분할/청크/기존 N_120 일치 (메타데이터만 대조, 원문 출력 금지)
    qs, _, _ = D.load_ds("hold", allow_holdout=True)
    n120_idx = D.stratified_indices(qs, N120_HOPS, salt=N120_SALT)
    aux480_idx = [i for i in range(len(qs)) if i not in set(n120_idx)]
    chk("holdout n120(120) + aux480(480) == 600 & 비겹침",
        len(n120_idx) == 120 and len(aux480_idx) == 480 and not (set(n120_idx) & set(aux480_idx)))
    chunks = [aux480_idx[i:i + CHUNK_SIZE] for i in range(0, len(aux480_idx), CHUNK_SIZE)]
    chk("청크 분할: 30문항 x 16청크 == 480", len(chunks) == 16 and all(len(c) == 30 for c in chunks))

    s2_n120 = E.load_jsonl(E.FINAL_DIR + "/raw/full_32k_nested_32k.jsonl")
    chk("봉인 S2 full_32k_nested_32k.jsonl 120행 qid 일치",
        len(s2_n120) == 120 and {r["qid"] for r in s2_n120} == {qs[i]["qid"] for i in n120_idx})

    for fn, exp_n in (
        ("closed_book_none.jsonl", 600), ("gold_only_none.jsonl", 600),
        ("wm_2k_batch_32k.jsonl", 600), ("wm_select_reread_32k.jsonl", 600),
        ("wm_iter_evict_32k.jsonl", 600), ("wm_active_route_32k.jsonl", 600),
        ("wm_iter_evict_1m.jsonl", 600), ("rag_32k_mdr_1m.jsonl", 120),
    ):
        p = E.FINAL_DIR + "/raw/" + fn
        ok = os.path.exists(p) and len(E.load_jsonl(p)) == exp_n
        chk("S2 봉인 참조 파일 존재 및 행수(%s==%d)" % (fn, exp_n), ok)

    # Lenient-A 단위 검사
    a1, ok1 = extract_lenient_a('{"facts": [', '{"source":"P0001","fact":"x"}], "answer": "Paris", "citations": ["P0001"]}')
    a2, ok2 = extract_lenient_a('{"facts": [', 'x"}], "answer": "Unclosed Ans')
    chk("Lenient-A 정상/미닫힘 복구", a1 == "Paris" and ok1 is True and a2 == "Unclosed Ans" and ok2 is False)

    # _strip_to_s2_record 키 일치 확인 (S2 봉인 원레코드와 정확히 동일 키 집합)
    s2_keys = set(s2_n120[0].keys())
    dummy_dual = {k: 0 for k in s2_keys}
    dummy_dual.update({"f1_256": 1.0, "em_256": 1.0, "raw_256": "x"})
    chk("_strip_to_s2_record 키 == S2 봉인 레코드 키 집합", set(_strip_to_s2_record(dummy_dual).keys()) == s2_keys)

    print("=== CPU 검증 실패 %d건 %s ===" % (len(fails), fails), flush=True)
    sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu-check", action="store_true")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--run", action="store_true")
    args = ap.parse_args()

    if args.cpu_check:
        run_cpu_check()
    elif args.smoke:
        run_smoke()
    elif args.run:
        run_confirm()


if __name__ == "__main__":
    main()
