"""Sprint 2 사전 검증 스크립트 (SPRINT2_SPEC.ko.md v1.1 §6).

모드:
  python verify_s2.py --cpu-only   : GPU 미사용 단위·무누출·파서·예산·채점·부트스트랩 검증
  python verify_s2.py --gpu-smoke  : (코디네이터 허가 후) probe_dev 3문항 전 조건 E2E + left-padding 동등성 + GPU 0 MiB 확인
"""
import argparse
import copy
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

import env_setup as E

RESULT = {}
FAILS = []


def check(name, ok, detail=""):
    RESULT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- CPU 검증
def test_split_readonly_and_nonleak():
    import s2_data as D
    import s2_retrieval as R
    import s2_wm as W
    import s2_reader as P
    import s2_metrics as M
    import s2_run as S2

    man_ok = os.path.exists(E.S1_SPLITS + "/SPLIT_MANIFEST.json")
    probe_ok = os.path.exists(E.S1_SPLITS + "/probe_dev.json") and os.path.exists(E.S1_SPLITS + "/probe_dev_subpool.npz")
    qwen_ok = os.path.exists(E.QWEN_DIR + "/tokenizer.json")
    ml_dir_ok = os.path.exists(E.MINILM_DIR + "/tokenizer.json")
    check("S1 분할/모델 읽기 전용 경로 존재", man_ok and probe_ok and qwen_ok and ml_dir_ok,
          {"manifest": man_ok, "probe": probe_ok, "qwen": qwen_ok, "minilm_dir": ml_dir_ok,
           "minilm_ckpt_exists": os.path.exists(E.S1_MINILM_CKPT)})

    blocked = False
    try:
        D.load_ds("hold", allow_holdout=False)
    except PermissionError:
        blocked = True
    check("holdout_eval 기본 열람 차단(PermissionError)", blocked)

    # 소스 수준 누출 검사: holdout_eval 파일 경로 참조는 s2_data.ds_paths 내로만 한정, allow_holdout=True 호출은 stage_final 내에만 존재
    for mod in (D, R, W, P, M, S2):
        src = inspect.getsource(mod)
        if mod is not D:
            has_hold_path = bool(re.search(r"holdout_eval\.(json|npz)|splits/private", src))
            check(f"모듈 {mod.__name__}에 holdout_eval 파일 경로 직접 참조 없음", not has_hold_path)
        if mod is not S2:
            has_allow_call = bool(re.search(r"(load_ds|ds_paths)\([^)]*allow_holdout\s*=\s*True", src))
            check(f"모듈 {mod.__name__}에 allow_holdout=True 호출 없음", not has_allow_call)
    tune_src = inspect.getsource(S2.stage_tune)
    check("stage_tune에서 hold/allow_holdout=True 미사용",
          ("allow_holdout=True" not in tune_src) and ('load_ds("hold"' not in tune_src))

    qs, paras, sub = D.load_ds("probe", allow_holdout=False)
    n30 = D.stratified_indices(qs, {2: 10, 3: 10, 4: 10})
    n90 = D.stratified_indices(qs, {2: 30, 3: 36, 4: 24})
    smoke3 = D.select_smoke_3(qs)
    check("probe_dev 층화 표본 N_30(10/10/10), N_90(30/36/24), N_30⊂N_90, smoke_3",
          len(n30) == 30 and len(n90) == 90 and set(n30) <= set(n90) and len(smoke3) == 3
          and {qs[i]["hop"] for i in smoke3} == {2, 3, 4},
          {"n30": len(n30), "n90": len(n90), "smoke3_hops": [qs[i]["hop"] for i in smoke3]})


def test_parsers_and_caps():
    import s2_data as D
    import s2_wm as W
    tok = E.get_tokenizer()

    # 1. 최종 답변 프롬프트/파서
    pr, pf = W.build_final_prompt("Where was Bob born?", [("P0001", "Bob", "Bob was born in Lyon.")])
    ans, cites, facts, ok = W.parse_final_output(
        pf, '{"source": "P0001", "fact": "Bob was born in Lyon."}], "answer": "Lyon", "citations": ["P0001"]}'
    )
    check("최종 JSON 파서(유효 JSON)", ok and ans == "Lyon" and cites == ["P0001"] and len(facts) == 1)

    pr_cb, pf_cb = W.build_final_prompt("Capital of France?", [])
    ans_cb, cites_cb, _, ok_cb = W.parse_final_output(pf_cb, 'Paris", "citations": []}')
    check("최종 closed_book 프리필 파서", ok_cb and ans_cb == "Paris" and cites_cb == [])

    ans_fb, cites_fb, _, ok_fb = W.parse_final_output(
        pf, '{"source": "P0001", "fact": "x"}], "answer": "Lyon", "citations": ["P0001"'  # 닫히지 않은 JSON
    )
    check("최종 JSON 잘림 폴백 파서", (not ok_fb) and ans_fb == "Lyon" and cites_fb == ["P0001"])

    # 2. ④b 선택 프롬프트/파서
    sel_pids, sel_ok, inv = W.parse_select_output(
        '{"selected": [', '"P0002", "P9999", "P0001", "P0002"]}', valid_pids={"P0001", "P0002", "P0003"}
    )
    check("④b 선택 파서(중복·유효외 P9999 제거)", sel_ok and sel_pids == ["P0002", "P0001"] and inv == 1,
          (sel_pids, sel_ok, inv))

    # 3. 스크래치패드 5줄 / <=150토큰 강제 제한
    raw_items = [
        {"source": "P0001", "fact": "First fact about Alpha city and its early founders in Europe."},
        {"source": "P9999", "fact": "Hallucinated ID should be rejected."},
        {"source": "P0002", "fact": "Second fact about Beta river crossing the northern valley."},
        {"source": "P0003", "fact": "Third fact about Gamma treaty signed in 1923 by leaders."},
        {"source": "P0004", "fact": "Fourth fact about Delta bridge construction in 1945."},
        {"source": "P0005", "fact": "Fifth fact about Epsilon mountain range and weather patterns."},
        {"source": "P0006", "fact": "Sixth fact should be evicted by 5-line cap."},
    ]
    kept, stext, ev_cnt, inv_cnt = W.enforce_scratchpad_limits(
        raw_items, valid_pids={"P0001", "P0002", "P0003", "P0004", "P0005", "P0006"}, tok=tok
    )
    stok = E.token_len(tok, stext)
    check("스크래치패드 5줄/<=150토큰 제한 및 환각 ID 차단",
          len(kept) <= 5 and stok <= 150 and ev_cnt >= 1 and inv_cnt == 1,
          {"lines": len(kept), "tokens": stok, "evicted": ev_cnt, "invalid_pid": inv_cnt})

    # 단일 초장문 사실도 <=150토큰으로 절단
    long_item = [{"source": "P0001", "fact": " ".join(["word%d" % i for i in range(180)])}]
    k_long, st_long, ev_long, _ = W.enforce_scratchpad_limits(long_item, {"P0001"}, tok)
    check("스크래치패드 단일 초장문 항목 <=150토큰 강제",
          len(k_long) == 1 and E.token_len(tok, st_long) <= 150 and ev_long >= 1,
          E.token_len(tok, st_long))

    # 4. 실제 probe_dev 초장문 문단(1159토큰 등) 포함 활성 창 <=900토큰 강제 검사
    _qs, paras, _sub = D.load_ds("probe", allow_holdout=False)
    longest_idx = int(np.argmax([p["ntok"] for p in paras]))
    normal_idxs = [i for i, p in enumerate(paras) if 90 <= p["ntok"] <= 130][:2]
    cand_extreme = [
        ("P0001", longest_idx, paras[longest_idx]["title"], paras[longest_idx]["text"]),
        ("P0002", normal_idxs[0], paras[normal_idxs[0]]["title"], paras[normal_idxs[0]]["text"]),
        ("P0003", normal_idxs[1], paras[normal_idxs[1]]["title"], paras[normal_idxs[1]]["text"]),
    ]
    for mode in ("evict", "route"):
        pr_ex, _, chosen_ex, def_ex, ptok_ex = W.pack_active_step_prompt(
            tok, mode, "Who founded the city mentioned in the longest passage?", kept, cand_extreme
        )
        check(f"활성 창 <=900토큰 강제({mode}, 최장 {paras[longest_idx]['ntok']}토큰 문단 포함)",
              ptok_ex <= 900 and len(chosen_ex) >= 1 and len(chosen_ex) + len(def_ex) == 3,
              {"ptok": ptok_ex, "chosen": len(chosen_ex), "deferred": len(def_ex)})

    # 5. ④ evict 및 ⑤ route 파서(유효 / 빈 배열 / 부분 복구 / 실패 시 직전 스크래치 유지)
    prev = [{"source": "P0001", "fact": "Kept prior fact."}]
    k1, _, ok1, _, _ = W.parse_evict_output(
        '{"scratchpad": [', '{"source": "P0001", "fact": "Kept prior fact."}, {"source": "P0002", "fact": "New fact."}]}',
        prev, {"P0001", "P0002"}, tok
    )
    k_fail, _, ok_fail, _, _ = W.parse_evict_output('{"scratchpad": [', 'GARBAGE OUTPUT NOT JSON', prev, {"P0001"}, tok)
    check("④ evict 파서(유효 및 실패 시 직전 스크래치 유지)", ok1 and len(k1) == 2 and (not ok_fail) and k_fail == prev)

    r1, _, suf1, nq1, okr1, _, _ = W.parse_route_output(
        '{"sufficient": ',
        'false, "next_query": "Where is B located?", "scratchpad": [{"source": "P0001", "fact": "A is B."}]}',
        prev, {"P0001"}, tok
    )
    r_trunc, _, suf_t, nq_t, okr_t, _, _ = W.parse_route_output(
        '{"sufficient": ',
        'true, "next_query": "", "scratchpad": [{"source": "P0001", "fact": "A is B."}',
        prev, {"P0001"}, tok
    )
    r_fail, _, suf_f, nq_f, okr_f, _, _ = W.parse_route_output(
        '{"sufficient": ', 'BROKEN', prev, {"P0001"}, tok
    )
    check("⑤ route 파서(완전/부분 복구/실패 폴백)",
          okr1 and (not suf1) and nq1 == "Where is B located?"
          and okr_t and suf_t and (not okr_f) and r_fail == prev)


def test_eviction_and_reopen_integrity():
    import s2_data as D
    import s2_retrieval as R
    import s2_wm as W

    qs, paras, _sub = D.load_ds("probe", allow_holdout=False)
    q = qs[0]
    opened_idxs = q["own_pool"][:6]
    pid2pool = {"P%04d" % (i + 1): pi for i, pi in enumerate(opened_idxs)}
    re = W.reopen_passages(["P0002", "P0005", "P0002"], pid2pool, paras, fallback_pool_idxs=opened_idxs)
    reopened_hashes = [E.para_hash(b[1], b[2]) for b in re["blocks"]]
    gold_hashes = [paras[opened_idxs[1]]["h"], paras[opened_idxs[4]]["h"]]
    check("축출 후 Pxxxx -> 원문 해시 100% 재열람 일치",
          re["hash_ok"] and (not re["used_fallback"]) and reopened_hashes == gold_hashes,
          {"reopened_pool": re["pool_idxs"], "hash_ok": re["hash_ok"]})

    re_fb = W.reopen_passages([], pid2pool, paras, fallback_pool_idxs=opened_idxs)
    check("빈 스크래치패드 재열람 폴백 동작",
          re_fb["hash_ok"] and re_fb["used_fallback"] and len(re_fb["blocks"]) == 5)

    # ⑤ 3종 질의 구성 검증
    scratch = [{"source": "P0001", "fact": "Alpha is in Beta."}, {"source": "P0002", "fact": "Beta is in Gamma."}]
    for qm in ("q_scratch_facts", "q_next_query", "q_scratch_passages"):
        pair, bq = R.build_active_route_query_pair(q["question"], scratch, "Where is Gamma?", paras, pid2pool, qm)
        ok_q = (pair[0] == q["question"]) and bool(pair[1]) and bool(bq)
        check(f"⑤ 질의 구성 모드({qm})", ok_q, {"len_b": len(pair[1]), "bm_q": bq[:40]})


def test_oracle_h_free_and_retrieval_equality():
    import torch
    import s2_data as D
    import s2_retrieval as R
    import s2_reader as P

    qs, paras, sub = D.load_ds("probe", allow_holdout=False)
    n30 = D.stratified_indices(qs, {2: 10, 3: 10, 4: 10})
    ctx = D.S2Ctx("probe", qs, paras, sub)

    # 결정적 CPU 모의 스코어러 (q["hop"] 전혀 미참조)
    class MockScorer:
        def __init__(self, c):
            self.ctx = c
            self.Demb = None

        def logits(self, items):
            rows = []
            for qi, path in items:
                seed = int(hashlib.sha256((self.ctx.qs[qi]["qid"] + str(path)).encode()).hexdigest()[:8], 16)
                rs = np.random.RandomState(seed)
                rows.append(rs.randn(self.ctx.N).astype(np.float32))
            return torch.from_numpy(np.stack(rows))

        def q0_cosine(self, qsel):
            return self.logits([(qi, ()) for qi in qsel]).numpy()

    sc1 = MockScorer(ctx)
    ch_orig = R.beam_search_fixed_k4(ctx, sc1, "32k", B=4, K_hops=4, qsel=n30)
    mem_orig = {qi: R.fill_memory_k4(ctx, qi, ch_orig[qi], budget=2048) for qi in n30}

    # q["hop"], q["chain"], q["chain_pool"]를 훼손/삭제해도 결과 100% 동일해야 함
    qs_corrupt = copy.deepcopy(qs)
    for q in qs_corrupt:
        q["hop"] = 99
        del q["chain"]
        del q["chain_pool"]
    ctx_c = D.S2Ctx("probe", qs_corrupt, paras, sub)
    sc2 = MockScorer(ctx_c)
    ch_c = R.beam_search_fixed_k4(ctx_c, sc2, "32k", B=4, K_hops=4, qsel=n30)
    mem_c = {qi: R.fill_memory_k4(ctx_c, qi, ch_c[qi], budget=2048) for qi in n30}

    all_len4 = all(len(path) == 4 for qi in n30 for path, _ in ch_orig[qi])
    tok_ok = all(sum(int(ctx.ntok[p]) for p in mem_orig[qi]) <= 2048 for qi in n30)
    check("고정 깊이-4 빔 채움(오라클 H 훼손 불변, 체인 길이=4, 예산 <=2048)",
          ch_orig == ch_c and mem_orig == mem_c and all_len4 and tok_ok,
          {"mean_2k_passages": float(np.mean([len(mem_orig[qi]) for qi in n30]))})

    # 소스 검사: 제어 흐름/회수/종료 로직 내 오라클 hop 참조 0건 (결과 레코드 기록 `"hop": q["hop"]` 제외)
    hop_refs = []
    for fn in (R.beam_search_fixed_k4, R.fill_memory_k4, P.run_select_reread, P.run_iter_evict, P.run_active_route):
        src = inspect.getsource(fn)
        stripped = re.sub(r'"hop"\s*:\s*q\["hop"\]', "", src)
        if '["hop"]' in stripped or "['hop']" in stripped or ".hop" in stripped:
            hop_refs.append(fn.__name__)
    check("자율 회수/작업기억 제어 흐름에 오라클 hop 참조 0건", not hop_refs, hop_refs)

    # ② rag_32k_mdr 및 ① full_32k_nested 토큰 범위 검증
    q0_sim = sc1.q0_cosine(n30)
    rag_ok = True
    f32_ok = True
    for r, qi in enumerate(n30):
        idx_desc, t_desc = R.build_rag_32k_indices(ctx, qi, "1m", ch_orig[qi], q0_sim[r], "score_desc")
        idx_shuf, t_shuf = R.build_rag_32k_indices(ctx, qi, "1m", ch_orig[qi], q0_sim[r], "hash_shuffle")
        if not (30000 <= t_desc <= 32000 and t_desc == t_shuf and set(idx_desc) == set(idx_shuf)):
            rag_ok = False
        sub32 = ctx.subpool_32k_indices(qi)
        t32 = int(ctx.ntok[sub32].sum())
        if not (32000 <= t32 <= 32600):
            f32_ok = False
    check("② rag_32k_mdr(30K~32K, 정렬 간 집합 100% 일치) & ① full_32k_nested 구성", rag_ok and f32_ok)

    # ⑤ 미열람 마스크 + BM25 z-score 결합
    s_ml = np.zeros(ctx.N, dtype=np.float64)
    s_ml[5] = 10.0
    s_ml[6] = 5.0
    s_bm = np.zeros(ctx.N, dtype=np.float64)
    s_bm[6] = 20.0
    valid = ctx.cand["32k"][n30[0]].copy()
    valid[5] = False  # 이미 열람한 문단 제외
    comb = R.combine_ml_bm25_scores(s_ml, s_bm, valid, alpha=0.4)
    top3 = R.select_topk_unviewed(comb, k=3)
    check("⑤ 미열람 후보 마스크 + BM25 결합 선택(기열람 문단 제외)", 5 not in top3 and len(top3) == 3, top3)


def test_metrics_and_bootstrap():
    import s2_metrics as M
    import s2_run as S2

    q = {"qid": "q1", "hop": 2, "comp": "C1", "answer": "Paris", "aliases": ["Paris, France"], "chain_pool": [10, 20]}
    sc = M.score_one(q, "the Paris", ["P0001", "P0002"], {"P0001": 10, "P0002": 99}, [10, 20, 99], [10, 20, 99, 5])
    check("공식 채점기(Answer/Support/Joint/ActiveWM)",
          sc["em"] == 1.0 and sc["sup_em"] == 0.0 and sc["joint_em"] == 0.0
          and abs(sc["sup_rec"] - 0.5) < 1e-9 and sc["active_wm_sup_rec"] == 1.0
          and abs(sc["active_wm_sup_prec"] - 2 / 3) < 1e-9 and sc["opened_sup_rec"] == 1.0,
          sc)

    # 연속 F1 군집 부트스트랩 + Holm-Bonferroni + 4시간 예산 분기
    a = np.array([1.0, 0.8, 0.5, 0.9, 0.7, 0.6] * 4)
    b = np.array([0.5, 0.8, 0.2, 0.4, 0.7, 0.1] * 4)
    comps = ["c1", "c2", "c3", "c4", "c5", "c6"] * 4
    d = M.cluster_bootstrap_diff(a, b, comps, n_boot=2000)
    holm = M.holm_bonferroni([0.004, 0.03], alpha=0.05)
    est_over = S2.estimate_final_seconds({"wm_iter_evict": 12.0, "wm_active_route": 10.0}, skip_256k_full=False)
    est_skip = S2.estimate_final_seconds({"wm_iter_evict": 12.0, "wm_active_route": 10.0}, skip_256k_full=True)
    # WDDM 스와핑 방지: expandable_segments 미설정 확인
    no_exp = "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    check("연속 F1 군집 부트스트랩 / Holm 보정 / KV 분리 / 4시간 예산 추정 / WDDM 비확장",
          d["wins"] == 16 and d["losses"] == 0 and d["ci_lower_gt_0"]
          and holm[0]["rejected"] and holm[1]["rejected"]
          and abs(M.THEORETICAL_256K_KV_GIB - 36.0) < 1e-9
          and est_over["total_hours"] > 4.0 and est_skip["total_seconds"] < est_over["total_seconds"]
          and no_exp,
          {"boot": d, "holm": holm, "est_over_h": round(est_over["total_hours"], 2),
           "est_skip_h": round(est_skip["total_hours"], 2), "no_expandable_segments": no_exp})

    # 무손실 디스크 복원 검증 (기존 final/raw/*.jsonl 존재 시 aggregate_records 정밀 일치 확인; 원문 미출력)
    for cname, sc, exp in (
        ("wm_2k_batch", "32k", (49.06, 41.67, 71.90, 86.07)),
        ("wm_iter_evict", "32k", (49.06, 41.50, 55.15, 58.31)),
    ):
        rp = "%s/raw/%s_%s.jsonl" % (E.FINAL_DIR, cname, sc)
        if os.path.exists(rp):
            recs = E.load_jsonl(rp)
            summ = M.aggregate_records(recs, extra={"reused_from_disk": True, "cond": cname, "scale": sc})
            ov = summ["overall"]
            got = (round(ov["ans_f1"], 2), round(ov["ans_em"], 2),
                   round(ov["sup_rec"], 2), round(ov["active_wm_sup_rec"], 2))
            check(f"체크포인트 무손실 복원({cname}|{sc}, s2.log 소수점 2자리 일치)",
                  len(recs) == 600 and got == exp, {"got": got, "expected": exp})


# ---------------------------------------------------------------- GPU 스모크 자식 (허가 시에만 실행)
def gpu_smoke_child():
    import torch
    import s2_data as D
    import s2_metrics as M
    import s2_reader as P
    import s2_retrieval as R
    import s2_run as S2
    import s2_wm as W

    qs, paras, sub = D.load_ds("probe", allow_holdout=False)
    ctx = D.S2Ctx("probe", qs, paras, sub)
    smoke_idx = D.select_smoke_3(qs)

    ml, ml_cfg = R.MiniLM.from_s1_checkpoint()
    Demb = ml.doc_matrix(ctx.paras)
    scorer = R.MiniScorer(ml, Demb, ml_cfg["tau"], ctx)
    reader = P.QwenReader()

    out = {"smoke_qids": [qs[i]["qid"] for i in smoke_idx], "conditions": {}}
    # 1. left-padding 배치(max_bs=16) vs 단일(bs=1) 동등성 검증 (N_30 wm_2k_batch)
    eq_idx = D.stratified_indices(qs, {2: 10, 3: 10, 4: 10}, salt="s2_32k_sub")
    q0_eq = scorer.q0_cosine(eq_idx)
    pre_eq = P.precompute_mdr_2k(ctx, scorer, "1m", eq_idx, q0_sim=q0_eq)
    test_prompts, test_prefills, test_q, test_maps, test_pools = [], [], [], [], []
    for qi in eq_idx:
        pidxs = pre_eq["mem_by_q"][qi]
        bl, pm = P._blocks_from_pool(paras, pidxs)
        pr, pf = W.build_final_prompt(qs[qi]["question"], bl)
        test_prompts.append(pr)
        test_prefills.append(pf)
        test_q.append(qs[qi])
        test_maps.append(pm)
        test_pools.append(pidxs)
    batch_outs, _, _ = reader.generate(test_prompts, max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=8, max_tokens_batch=12000)
    single_outs = []
    for pr in test_prompts:
        so, _, _ = reader.generate([pr], max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=1)
        single_outs.append(so[0])
    raw_exact_rate = float(np.mean([b == s for b, s in zip(batch_outs, single_outs)])) * 100.0
    ans_eq_cnt = 0
    f1_b = []
    f1_s = []
    for q, pf, pm, po, bo, so in zip(test_q, test_prefills, test_maps, test_pools, batch_outs, single_outs):
        ab, cb, _, _ = W.parse_final_output(pf, bo)
        as_, cs_, _, _ = W.parse_final_output(pf, so)
        if ab == as_:
            ans_eq_cnt += 1
        f1_b.append(M.score_one(q, ab, cb, pm, po)["f1"] * 100.0)
        f1_s.append(M.score_one(q, as_, cs_, pm, po)["f1"] * 100.0)
    ans_exact_rate = ans_eq_cnt / len(test_prompts) * 100.0
    f1_diff_pp = abs(float(np.mean(f1_b)) - float(np.mean(f1_s)))
    lp_single = reader.next_token_logprobs(test_prompts[0])
    out["left_padding_equiv"] = {
        "n_prompts": len(test_prompts),
        "raw_exact_match_rate": raw_exact_rate,
        "answer_exact_match_rate": ans_exact_rate,
        "f1_batch": float(np.mean(f1_b)),
        "f1_single": float(np.mean(f1_s)),
        "f1_diff_pp": f1_diff_pp,
        "first_token_top1": int(lp_single.argmax()),
    }

    # 2. 3문항 전 조건 E2E 스모크 + N_30 bs=16 처리량 기반 본실행 시간 추정
    n30_idx = eq_idx
    cb_r, cb_s = P.run_single_call_condition(reader, ctx, "closed_book", "none", n30_idx, max_bs=8)
    mem_map = {r["qid"]: r["em"] for r in cb_r}
    go_r, go_s = P.run_single_call_condition(reader, ctx, "gold_only", "none", n30_idx, mem_map=mem_map, max_bs=8)
    f32_r, f32_s = P.run_single_call_condition(reader, ctx, "full_32k_nested", "32k", smoke_idx, mem_map=mem_map, max_bs=1)

    q0_all = scorer.q0_cosine(smoke_idx)
    pre1m_s = P.precompute_mdr_2k(ctx, scorer, "1m", smoke_idx, q0_sim=q0_all)
    rag_r, rag_s = P.run_single_call_condition(
        reader, ctx, "rag_32k_mdr", "1m", smoke_idx,
        chains_by_q=pre1m_s["chains"], q0_sim=q0_all, rag_order="score_desc",
        ret_sec_per_q=pre1m_s["ret_sec_per_q"], mem_map=mem_map, max_bs=1
    )
    w2_r, w2_s = P.run_single_call_condition(
        reader, ctx, "wm_2k_batch", "1m", n30_idx,
        mem_by_q=pre_eq["mem_by_q"], ret_sec_per_q=pre_eq["ret_sec_per_q"], mem_map=mem_map, max_bs=8
    )
    of_r, of_s = P.run_single_call_condition(
        reader, ctx, "wm_2k_oracle_filter", "1m", n30_idx,
        mem_by_q=pre_eq["mem_by_q"], ret_sec_per_q=pre_eq["ret_sec_per_q"], mem_map=mem_map, max_bs=8
    )
    sr_r, sr_s = P.run_select_reread(
        reader, ctx, "1m", n30_idx, mem_by_q=pre_eq["mem_by_q"],
        ret_sec_per_q=pre_eq["ret_sec_per_q"], mem_map=mem_map, max_bs=8
    )
    ie_r, ie_s = P.run_iter_evict(
        reader, ctx, "1m", n30_idx, mem_by_q=pre_eq["mem_by_q"],
        ret_sec_per_q=pre_eq["ret_sec_per_q"], mem_map=mem_map, max_bs=8
    )
    ar_modes = {}
    for qm in ("q_scratch_facts", "q_next_query", "q_scratch_passages"):
        ar_r, ar_s = P.run_active_route(
            reader, ctx, ml, Demb, scorer, "1m", smoke_idx if qm != "q_scratch_passages" else n30_idx,
            query_mode=qm, alpha=0.2, mem_map=mem_map, max_bs=8
        )
        ar_modes[qm] = {
            **ar_s["overall"],
            "peak_allocated_mib": ar_s.get("peak_allocated_mib", 0.0),
            "peak_reserved_mib": ar_s.get("peak_reserved_mib", 0.0),
        }

    for name, summ in (
        ("closed_book", cb_s), ("gold_only", go_s), ("full_32k_nested", f32_s),
        ("rag_32k_mdr", rag_s), ("wm_2k_batch", w2_s), ("wm_2k_oracle_filter", of_s),
        ("wm_select_reread", sr_s), ("wm_iter_evict", ie_s),
    ):
        out["conditions"][name] = {
            **summ["overall"],
            "peak_allocated_mib": summ.get("peak_allocated_mib", 0.0),
            "peak_reserved_mib": summ.get("peak_reserved_mib", 0.0),
        }
    out["active_route_modes"] = ar_modes

    per_q = {
        "closed_book": cb_s["overall"]["mean_total_seconds"],
        "gold_only": go_s["overall"]["mean_total_seconds"],
        "full_32k_nested": f32_s["overall"]["mean_total_seconds"],
        "rag_32k_mdr": rag_s["overall"]["mean_total_seconds"],
        "wm_2k_batch": w2_s["overall"]["mean_total_seconds"],
        "wm_2k_oracle_filter": of_s["overall"]["mean_total_seconds"],
        "wm_select_reread": sr_s["overall"]["mean_total_seconds"],
        "wm_iter_evict": ie_s["overall"]["mean_total_seconds"],
        "wm_active_route": ar_modes["q_scratch_passages"]["mean_total_seconds"],
    }
    out["estimated_final_full"] = S2.estimate_final_seconds(per_q, skip_256k_full=False)
    out["estimated_final_skip_256k_full"] = S2.estimate_final_seconds(per_q, skip_256k_full=True)

    reader.close()
    ml.close()
    print("CHILD_JSON " + json.dumps(out, ensure_ascii=False, default=str))


def run_gpu_smoke():
    base = E.gpu_memory_used_mib()
    p = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--gpu_child"],
        capture_output=True, text=True, encoding="utf8", cwd=E.CODE_DIR
    )
    line = [l for l in p.stdout.splitlines() if l.startswith("CHILD_JSON ")]
    if p.returncode != 0 or not line:
        check("GPU 스모크 자식 프로세스 정상 종료", False, (p.stderr or "")[-1500:] + (p.stdout or "")[-500:])
        return
    out = json.loads(line[0][len("CHILD_JSON "):])
    eq = out["left_padding_equiv"]
    check("left-padding 배치(bs=8, max_tok=12000) vs 단일(bs=1) 동등성(F1 차 <=1.0%p)",
          eq["f1_diff_pp"] <= 1.0, eq)
    c = out["conditions"]
    ar_p = out["active_route_modes"]["q_scratch_passages"]
    vram_ok = all(
        d.get("peak_reserved_mib", 0.0) < 18 * 1024
        for d in (c["wm_2k_batch"], c["wm_select_reread"], c["wm_iter_evict"], ar_p)
    )
    check("전 조건 E2E 스모크 + 중간 활성 창 <=900토큰 + 해시 재열람 100% + JSON>=95% + 소형창 VRAM<18GiB",
          c["wm_iter_evict"]["max_step_prompt_tokens"] <= 900
          and ar_p["max_step_prompt_tokens"] <= 900
          and c["wm_iter_evict"]["reopen_hash_ok_rate"] == 100.0
          and c["wm_select_reread"]["reopen_hash_ok_rate"] == 100.0
          and ar_p["reopen_hash_ok_rate"] == 100.0
          and c["wm_iter_evict"]["interm_json_ok_rate"] >= 95.0
          and c["wm_select_reread"]["interm_json_ok_rate"] >= 95.0
          and ar_p["interm_json_ok_rate"] >= 95.0
          and vram_ok,
          {"conditions": c, "active_route_modes": out["active_route_modes"],
           "est_full_h": out["estimated_final_full"]["total_hours"],
           "est_skip256_h": out["estimated_final_skip_256k_full"]["total_hours"]})
    time.sleep(2)
    after = E.gpu_memory_used_mib()
    procs = E.gpu_compute_procs()
    for _ in range(10):
        if after <= 50 and not procs:
            break
        time.sleep(2)
        after = E.gpu_memory_used_mib()
        procs = E.gpu_compute_procs()
    check("GPU 메모리 해제(nvidia-smi 0 MiB, 컴퓨트 프로세스 0)", after <= 50 and not procs,
          {"before": base, "after": after, "procs": procs})
    RESULT["gpu_smoke_raw"] = out


def main():
    if "--gpu_child" in sys.argv:
        gpu_smoke_child()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-smoke", action="store_true")
    args = ap.parse_args()
    if not args.cpu_only and not args.gpu_smoke:
        ap.error("--cpu-only 또는 --gpu-smoke 중 하나 이상 지정해야 한다")

    t0 = time.time()
    for fn in (
        test_split_readonly_and_nonleak,
        test_parsers_and_caps,
        test_eviction_and_reopen_integrity,
        test_oracle_h_free_and_retrieval_equality,
        test_metrics_and_bootstrap,
    ):
        try:
            fn()
        except Exception:
            import traceback
            check(fn.__name__ + " 실행 오류 없음", False, traceback.format_exc()[-1200:])

    if args.gpu_smoke:
        try:
            run_gpu_smoke()
        except Exception:
            import traceback
            check("run_gpu_smoke 실행 오류 없음", False, traceback.format_exc()[-1200:])

    RESULT["_summary"] = {
        "mode": "gpu_smoke" if args.gpu_smoke else "cpu_only",
        "fails": FAILS,
        "seconds": time.time() - t0,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_name = "VERIFY_S2_GPU.json" if args.gpu_smoke else "VERIFY_S2_CPU.json"
    E.jdump(RESULT, E.WORK_D + "/" + out_name)
    print("=== 실패 %d건 %s (%.1fs) ===" % (len(FAILS), FAILS, time.time() - t0))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
