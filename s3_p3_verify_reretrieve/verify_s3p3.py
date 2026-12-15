"""Sprint 3 Phase 3 (`verify_re_retrieve_s3_p3`) 단위 및 GPU 스모크 검증 스크립트.

CLI:
  python verify_s3p3.py --cpu-only   (CUDA 없이 전 단위 검증, holdout 미열람)
  python verify_s3p3.py --gpu-smoke  (probe_dev 3문항 C2 + Stage A + P3 E2E 스모크, VRAM < 14 GiB, 종료 후 0 MiB)
"""
import argparse
import inspect
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

P3_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if P3_CODE_DIR not in sys.path:
    sys.path.insert(0, P3_CODE_DIR)
if sys.path[0] != P3_CODE_DIR:
    sys.path.remove(P3_CODE_DIR)
    sys.path.insert(0, P3_CODE_DIR)

import numpy as np

import env_setup as E
import s3p2_data as D2
import s3p2_qa_metrics as M2
if sys.path[0] != P3_CODE_DIR:
    if P3_CODE_DIR in sys.path:
        sys.path.remove(P3_CODE_DIR)
    sys.path.insert(0, P3_CODE_DIR)
import s3p3_prompts_metrics as PM
import s3p3_retrieval as R3
import s3p3_runner as RRUN

RESULT = {}
FAILS = []


def check(name, ok, detail=""):
    RESULT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:300] if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


def test_env_and_isolation():
    check("env: expandable_segments 미설정 및 sys.path[0]==P3_CODE_DIR",
          ("expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
          and (sys.path[0].replace("\\", "/") == P3_CODE_DIR))
    blocked = False
    try:
        D2.load_eval_ctx("hold", allow_holdout=False)
    except PermissionError:
        blocked = True
    check("격리: load_eval_ctx('hold', allow_holdout=False) PermissionError 차단", blocked)
    tune_src = inspect.getsource(RRUN.stage_tune)
    check("격리: stage_tune 내부에 allow_holdout=True 미존재", "allow_holdout=True" not in tune_src)


def test_parse_audit_guards():
    p2p = {"P0001": 10, "P0002": 20, "P0003": 30}
    cited = [10, 20, 30]
    pf = '{"verified_steps": ['

    # 1) 정상 완결 체인 + verified_steps 우선 추출(verified_sources 와 다를 때 verified_steps 우선)
    gen_ok = ('{"source": "P0001", "fact": "A->B"}, {"source": "P0002", "fact": "B->C"}], '
              '"verified_sources": ["P0003"], "missing_link": "none", "missing_query": "", "chain_closed": true}')
    r1 = PM.parse_audit_output(pf, gen_ok, p2p, "C", cited, "Q?")
    check("Stage A 파서: verified_steps 우선 & 완결 체인(chain_closed=True, trigger=False)",
          r1["json_ok"] is True and r1["verified_pool_idxs"] == [10, 20]
          and r1["chain_closed"] is True and PM.is_trigger_needed(r1, "C") is False, r1)

    # 2) verified_steps 비었을 때 verified_sources 폴백
    gen_vs = '], "verified_sources": ["P0002"], "missing_link": "none", "missing_query": "", "chain_closed": true}'
    r2 = PM.parse_audit_output(pf, gen_vs, p2p, "C", cited, "Q?")
    check("Stage A 파서: verified_steps 공백 시 verified_sources 폴백",
          r2["verified_pool_idxs"] == [20] and r2["chain_closed"] is True, r2)

    # 3) 일관성 가드: ans_p1=='unknown' -> chain_closed=False 강제
    r3 = PM.parse_audit_output(pf, gen_ok, p2p, "unknown", cited, "Q?")
    check("Stage A 일관성 가드: ans_p1=='unknown' 이면 chain_closed=False 강제",
          r3["chain_closed"] is False and PM.is_trigger_needed(r3, "unknown") is True)

    # 4) 일관성 가드: verified_pool_idxs 비었으면 chain_closed=False 강제
    gen_empty_v = '], "verified_sources": ["P9999"], "missing_link": "none", "missing_query": "", "chain_closed": true}'
    r4 = PM.parse_audit_output(pf, gen_empty_v, p2p, "C", cited, "Q?")
    check("Stage A 일관성 가드: verified_pool_idxs==[] 이면 chain_closed=False 강제",
          r4["verified_pool_idxs"] == [] and r4["chain_closed"] is False)

    # 5) 일관성 가드: missing_link != 'none' -> chain_closed=False 강제
    gen_ml = ('{"source": "P0001", "fact": "f"}], "verified_sources": ["P0001"], '
              '"missing_link": "country of shipyard", "missing_query": "Tarsa Shipyard country", "chain_closed": true}')
    r5 = PM.parse_audit_output(pf, gen_ml, p2p, "C", cited, "Q?")
    check("Stage A 일관성 가드: missing_link 존재 시 chain_closed=False 강제",
          r5["chain_closed"] is False and r5["missing_query"] == "Tarsa Shipyard country")

    # 6) JSON 파싱 실패 폴백
    r6 = PM.parse_audit_output(pf, '{"source": "P0001", truncated garbage', p2p, "C", cited, "What is Q?")
    check("Stage A 파서: JSON 실패 시 cited[:2]·question·chain_closed=False 안전 폴백",
          r6["json_ok"] is False and r6["verified_pool_idxs"] == [10, 20]
          and r6["missing_query"] == "What is Q?" and r6["chain_closed"] is False, r6)


def test_anchor_and_extra_prefix():
    ntok = np.array([300, 350, 400, 200, 150], dtype=np.int64)
    # 1) <= 900 상한
    anc, used = R3.select_anchor_pool({"json_ok": True, "verified_pool_idxs": [0, 1, 2, 3]}, [0, 1], ntok, max_anchor_tokens=900)
    check("select_anchor_pool: 누적 <= 900 상한 준수", anc == [0, 1, 3] and used == 850 and used <= 900, (anc, used))
    # 2) json_ok=True, verified=[] -> 빈 앵커 허용
    anc_e, used_e = R3.select_anchor_pool({"json_ok": True, "verified_pool_idxs": []}, [0, 1], ntok, max_anchor_tokens=900)
    check("select_anchor_pool: json_ok=True 시 빈 앵커 [] 허용", anc_e == [] and used_e == 0)
    # 3) json_ok=False -> cited[:2] 폴백
    anc_f, used_f = R3.select_anchor_pool({"json_ok": False, "verified_pool_idxs": [4]}, [1, 2, 3], ntok, max_anchor_tokens=900)
    check("select_anchor_pool: json_ok=False 시 cited[:2] 폴백", anc_f == [1, 2] and used_f == 750)

    # 4) extra_prefix_pool_idxs (P_anchor ∪ cites_p2 순서 보존 중복 제거, <= 1200 토큰)
    paras = [{"title": "T%d" % i, "text": "body %d" % i, "ntok": 400} for i in range(6)]
    pool_p2 = [1, 2, 3, 4]
    _, p2p = M2.blocks_from_pool(paras, pool_p2)
    # P_anchor = [0, 2], cites_p2 = ["P0002"(idx 2, 중복), "P0003"(idx 3), "P0004"(idx 4, 1600 초과로 탈락)]
    blocks, aud_p2p, c_idxs = PM.build_audit_cited_blocks(
        paras, pool_p2, ["P0002", "P0003", "P0004"], max_cited_tokens=1200,
        pid2pool_p1=p2p, extra_prefix_pool_idxs=[0, 2],
    )
    check("build_audit_cited_blocks: extra_prefix_pool_idxs (P_anchor ∪ cites_p2) 중복제거·토큰<=1200",
          c_idxs == [0, 2, 3] and aud_p2p == {"P0001": 0, "P0002": 2, "P0003": 3} and len(blocks) == 3,
          (c_idxs, aud_p2p))


def test_re_retrieve_and_bm25_query():
    import torch

    # 1) build_bm25_query: missing_query 단독 vs 폴백
    q1 = R3.build_bm25_query("Where was RareOneHopEntity born?", "Tarsa Shipyard country", [])
    check("build_bm25_query: 비불용어>=2 이면 missing_query 단독 (원 질문 1홉 개체 배제)",
          q1 == "Tarsa Shipyard country" and "RareOneHopEntity" not in q1, q1)
    q2 = R3.build_bm25_query("Where is Harbor Bell built?", "the in", [{"source": "P0001", "fact": "Harbor Bell at Tarsa"}])
    check("build_bm25_query: 비불용어<2 이면 verified_steps + Q 폴백",
          "Harbor Bell at Tarsa" in q2 and "Where is Harbor Bell built?" in q2, q2)

    # 2) re_retrieve_missing_link 토이 CPU 테스트: pool_p1 100% 배제 + W <= 2048 엄격 상한
    N = 40
    paras = [
        {"h": "h%d" % i, "title": "Doc %d" % i, "text": ("Tarsa Shipyard country location " if i == 25 else "filler ") + "word%d" % i,
         "ntok": 180 + (i % 5) * 20}
        for i in range(N)
    ]
    qs = [{"qid": "q0", "hop": 3, "question": "Where is Tarsa Shipyard?", "chain_pool": [2, 25, 26], "own_pool": list(range(10)), "comp": "C0"}]
    sub = {"own": np.full((1, 20), -1, dtype=np.int32), "perm": np.full((1, N), -1, dtype=np.int32),
           "n32": np.array([15], dtype=np.int32), "n256": np.array([30], dtype=np.int32)}
    sub["own"][0, :10] = np.arange(10)
    sub["perm"][0, :N - 10] = np.arange(10, N)
    ctx = D2.EvalCtx("toy", qs, paras, sub)

    class ToyMiniLM:
        def query_matrix(self, items, bs=1, count=False):
            v = torch.zeros((len(items), 4))
            v[:, 0] = 1.0
            return v

    class ToyScorer:
        def __init__(self):
            self.ml = ToyMiniLM()
            self.Demb = torch.zeros((N, 4))
            self.Demb[:, 0] = torch.linspace(0.1, 0.9, N)
            self.Demb[25, 0] = 1.0
            self.Demb[26, 0] = 0.98
            self.tau = 0.05

        def logits(self, items):
            L = torch.zeros((len(items), N))
            L[:, 25] = 8.0
            L[:, 26] = 7.5
            L[:, 27] = 6.0
            L[:, 0] = 20.0  # pool_p1 내부 문단 — 반드시 배제되어야 함!
            return L

    scorer = ToyScorer()
    pool_p1 = list(range(12))
    q0_row = np.linspace(0.9, 0.1, N)

    for mode in ("single_hybrid", "beam2_hybrid"):
        for anchors in ([], [2], [2, 5]):
            p2, used = R3.re_retrieve_missing_link(
                ctx, scorer, 0, pool_p1, anchors, "Tarsa Shipyard country", q0_row,
                mode=mode, alpha=0.3, budget=2048,
            )
            non_anc_p1 = set(pool_p1) - set(anchors)
            leaked = set(p2) & non_anc_p1
            real_tok = int(sum(int(ctx.ntok[p]) for p in p2))
            ok = (
                (not leaked)
                and (p2[:len(anchors)] == anchors)
                and (len(p2) == len(set(p2)))
                and (real_tok == used)
                and (used <= 2048)
                and (25 in p2)
            )
            check("re_retrieve_missing_link (%s, anchors=%s, k_keep=0): pool_p1 배제·W<=2048·누락고리 회수" % (mode, anchors),
                  ok, {"n": len(p2), "used": used, "leaked": leaked, "has_25": 25 in p2})

    # 3) k_keep=4, max_keep_tokens=1100 검증: pool_p1[:4] 미인용 근거 보존 + pool_p1[4:]\anchor 축출 + keep<=1100 + W<=2048
    #    anchor=[6](pool_p1[4:] 위치) 을 주어 anchor 가 먼저 보존되고 이어 pool_p1[:4] 가 중복 없이 붙는지 확인!
    for mode in ("single_hybrid", "beam2_hybrid"):
        anchors_k = [6, 2]
        p2, used = R3.re_retrieve_missing_link(
            ctx, scorer, 0, pool_p1, anchors_k, "Tarsa Shipyard country", q0_row,
            mode=mode, alpha=0.3, budget=2048, k_keep=4, max_keep_tokens=1100,
        )
        expected_keep = [6, 2, 0, 1, 3]  # dedup(anchor + pool_p1[:4]): 토큰합 = 200+220+180+200+240 = 1040 <= 1100
        keep_tok = int(sum(int(ctx.ntok[p]) for p in expected_keep))
        evicted_tail = set(pool_p1[4:]) - set(anchors_k)
        leaked_tail = set(p2) & evicted_tail
        real_tok = int(sum(int(ctx.ntok[p]) for p in p2))
        ok_k = (
            p2[:len(expected_keep)] == expected_keep
            and keep_tok <= 1100
            and (not leaked_tail)
            and (len(p2) == len(set(p2)))
            and (real_tok == used)
            and (used <= 2048)
            and (25 in p2)
        )
        check("re_retrieve_missing_link (%s, k_keep=4, max_keep=1100): 상위빔 보존·꼬리 축출·W<=2048" % mode,
              ok_k, {"head": p2[:len(expected_keep)], "keep_tok": keep_tok, "used": used,
                     "leaked_tail": leaked_tail, "has_25": 25 in p2})

    # max_keep_tokens 엄격 초과 상한 테스트 (큰 토큰 문단에서 keep<=1100 유지, 잔여 예산 새 문단 채움)
    p2_tight, used_tight = R3.re_retrieve_missing_link(
        ctx, scorer, 0, pool_p1, [6, 2], "Tarsa Shipyard country", q0_row,
        mode="single_hybrid", alpha=0.3, budget=2048, k_keep=4, max_keep_tokens=500,
    )
    kept_from_p1 = [p for p in p2_tight if p in set(pool_p1)]
    kept_from_p1_tok = int(sum(int(ctx.ntok[p]) for p in kept_from_p1))
    check("re_retrieve_missing_link: max_keep_tokens=500 상한 강제 및 새 서고 채움",
          kept_from_p1 == [6, 2] and kept_from_p1_tok <= 500 and used_tight <= 2048 and (25 in p2_tight),
          {"kept_from_p1": kept_from_p1, "kept_tok": kept_from_p1_tok, "used": used_tight})

    check("s3p3_runner 상수: TUNE_K_KEEPS==(0,3,4) & MAX_KEEP_TOKENS==1100",
          RRUN.TUNE_K_KEEPS == (0, 3, 4) and RRUN.MAX_KEEP_TOKENS == 1100)


def test_scoring_and_decision_flags():
    q = {"qid": "qt", "hop": 3, "comp": "C1", "answer": "Paris", "aliases": [], "chain_pool": [1, 2, 3]}
    p1 = [1, 10, 11]
    p2 = [1, 2, 3]
    p2p = {"P0001": 1, "P0002": 2, "P0003": 3}
    rec = PM.score_p3_record(
        q=q, ans_final="Paris", ans_strict="Paris", cites_final=["P0001", "P0002", "P0003"],
        pid2pool_final=p2p, pool_final=p2, pool_p1=p1, pool_p2=p2, parsed_ok=True,
        pass1_prompt_tokens=2000, audit_prompt_tokens=500, pass2_prompt_tokens=1900,
        passage_tokens_final=1800, triggered=True, adopted_pass2=True, cond_name="p3",
        retrieval_seconds=0.2, audit_seconds=0.5, pass2_seconds=1.5, reader1_seconds=1.2, budget=2048,
    )
    ok_rec = (
        rec["opened_pool_idxs"] == [1, 10, 11, 2, 3]
        and rec["opened_sup_rec"] == 1.0 and rec["opened_complete"] == 1.0
        and rec["pass2_awm_rec"] == 1.0 and rec["pass2_awm_complete"] == 1.0
        and rec["peak_active_prompt_tokens"] == 2000
        and rec["cumulative_active_prompt_tokens"] == 4400
        and rec["cumulative_attn_flops_proxy"] == 2000 ** 2 + 500 ** 2 + 1900 ** 2
        and abs(rec["total_seconds"] - 3.4) < 1e-9
    )
    check("score_p3_record: opened_pool(p1∪p2) SupRec·peak/cum 토큰·FLOPs 정확도", ok_rec,
          {k: rec[k] for k in ("opened_pool_idxs", "opened_sup_rec", "peak_active_prompt_tokens", "cumulative_active_prompt_tokens")})

    # 보존/구제 행렬
    c0 = [{"qid": "q%d" % i, "em": 1.0 if i < 4 else 0.0} for i in range(10)]
    # q0..q2 유지(3), q3 삭제(1), q4..q6 구제(3), q7..q9 오답유지(3) -> pres=75%, resc=50%, net=+20%p
    cond = [{"qid": "q%d" % i, "em": 1.0 if i in (0, 1, 2, 4, 5, 6) else 0.0} for i in range(10)]
    mat = PM.compute_preservation_rescue_matrix(cond, c0)
    check("compute_preservation_rescue_matrix: 보존 75%·구제 50%·순변화 +20%p",
          mat["n_preserved"] == 3 and mat["n_erased"] == 1 and mat["n_rescued"] == 3
          and abs(mat["preservation_rate"] - 75.0) < 1e-9
          and abs(mat["rescue_rate"] - 50.0) < 1e-9
          and abs(mat["net_em_delta_pp"] - 20.0) < 1e-9, mat)

    # 판정 플래그
    fl = PM.evaluate_p3_decision_flags(
        {"superior": True}, {"superior": True}, {"superior": False}, {"superior": False, "non_inferior": True}
    )
    check("evaluate_p3_decision_flags: H3-3a/b/c 플래그 매핑",
          fl["H3_3a_p3_vs_c0_all_superior"] is True and fl["H3_3b_p3_vs_c1_all_superior"] is False
          and fl["H3_3c_p3_vs_c2_all_non_inferior"] is True)


def test_accept_policy_cpu():
    """s3p3_runner._assemble_p3_records 의 direct / verified_upgrade 동작 및 extra_prefix 전달 검증."""
    paras = [{"h": "h%d" % i, "title": "T%d" % i, "text": "body %d" % i, "ntok": 100} for i in range(6)]
    qs = [
        {"qid": "q0", "hop": 2, "comp": "C0", "question": "Q0?", "answer": "Paris", "aliases": [], "chain_pool": [0, 3]},
        {"qid": "q1", "hop": 2, "comp": "C1", "question": "Q1?", "answer": "Rome", "aliases": [], "chain_pool": [1, 4]},
    ]
    ctx = SimpleNamespace(qs=qs, paras=paras)
    wm2k = {0: ([0, 1], 200), 1: ([1, 2], 200)}
    c0_by_qid = {
        "q0": {"qid": "q0", "answer_pred": "Lyon", "answer_strict": "Lyon", "citations": ["P0001"], "json_ok": True,
               "active_prompt_tokens": 800, "reader_seconds": 1.0, "retrieval_seconds": 0.1},
        "q1": {"qid": "q1", "answer_pred": "Rome", "answer_strict": "Rome", "citations": ["P0001"], "json_ok": True,
               "active_prompt_tokens": 800, "reader_seconds": 1.0, "retrieval_seconds": 0.1},
    }
    aud1 = {
        0: {"triggered": True, "verified_pool_idxs": [0], "audit_prompt_tokens": 300, "audit_seconds": 0.2},
        1: {"triggered": True, "verified_pool_idxs": [1], "audit_prompt_tokens": 300, "audit_seconds": 0.2},
    }
    p2_cand = {
        0: {"pool_p2": [0, 3], "passage_tokens_p2": 200, "pid2pool_p2": {"P0001": 0, "P0002": 3},
            "ans_p2": "Paris", "ans_p2_strict": "Paris", "cites_p2": ["P0002"], "json_ok_p2": True,
            "pass2_prompt_tokens": 820, "pass2_seconds": 1.1, "reret_seconds": 0.05},
        1: {"pool_p2": [1, 4], "passage_tokens_p2": 200, "pid2pool_p2": {"P0001": 1, "P0002": 4},
            "ans_p2": "unknown", "ans_p2_strict": "unknown", "cites_p2": [], "json_ok_p2": True,
            "pass2_prompt_tokens": 820, "pass2_seconds": 1.1, "reret_seconds": 0.05},
    }

    seen_prompts = []

    class FakeQwen:
        def generate(self, prompts, **kw):
            seen_prompts.extend(prompts)
            # P0001(anchor=0) + P0002(cite=3) 가 모두 들어왔는지 보고 chain_closed=true 반환
            gen = ('{"source": "P0001", "fact": "f1"}, {"source": "P0002", "fact": "f2"}], '
                   '"verified_sources": ["P0001", "P0002"], "missing_link": "none", "missing_query": "", "chain_closed": true}')
            return [gen for _ in prompts], [410 for _ in prompts], [0.3 for _ in prompts]

    recs_d, _, _, n_a2_d = RRUN._assemble_p3_records(
        FakeQwen(), ctx, [0, 1], c0_by_qid, wm2k, aud1, p2_cand,
        policy="direct", extra_prefix_by_qi={0: [0], 1: [1]}, cond_name="p3_d", ret_sec_per_q=0.1,
    )
    check("accept_policy='direct': 유효 2차 채택(q0), unknown 2차는 1차 폴백(q1)",
          recs_d[0]["answer_pred"] == "Paris" and recs_d[0]["adopted_pass2"] is True
          and recs_d[1]["answer_pred"] == "Rome" and recs_d[1]["adopted_pass2"] is False and n_a2_d == 0)

    recs_v, _, _, n_a2_v = RRUN._assemble_p3_records(
        FakeQwen(), ctx, [0, 1], c0_by_qid, wm2k, aud1, p2_cand,
        policy="verified_upgrade", extra_prefix_by_qi={0: [0], 1: [1]}, cond_name="p3_v", ret_sec_per_q=0.1,
    )
    # q0 의 2차 감사 프롬프트에 extra_prefix(T0) 와 cites_p2(T3) 가 모두 포함되었는지 확인!
    has_union = bool(seen_prompts) and ("T0" in seen_prompts[0]) and ("T3" in seen_prompts[0])
    check("accept_policy='verified_upgrade': P_anchor∪cites_p2 2차 감사 및 누적 토큰/FLOPs 반영",
          n_a2_v == 1 and has_union
          and recs_v[0]["answer_pred"] == "Paris" and recs_v[0]["adopted_pass2"] is True
          and recs_v[0]["audit2_prompt_tokens"] == 410
          and recs_v[0]["cumulative_active_prompt_tokens"] == 800 + 300 + 820 + 410
          and recs_v[1]["answer_pred"] == "Rome" and recs_v[1]["adopted_pass2"] is False,
          {"n_a2": n_a2_v, "has_union": has_union, "cum_tok": recs_v[0]["cumulative_active_prompt_tokens"]})


# ------------------------------ GPU 스모크 자식 ------------------------------
def gpu_smoke_child():
    import torch
    import s3p2_lora_qwen as Q2

    ctx_p = D2.load_eval_ctx("probe", allow_holdout=False)
    smoke_idx = D2.select_smoke_3(ctx_p.qs)
    ml, Demb, tau = R3.load_locked_minilm(device="cuda", paras=ctx_p.paras)
    ret = RRUN.compute_minilm_1m_retrieval(ctx_p, ml, Demb, tau, smoke_idx, cache_path=None, allow_rerun=True)
    scorer = ret["scorer"]
    qwen = Q2.UnifiedQwenLoRA(device="cuda")
    out = {"smoke_idx": smoke_idx}
    try:
        # 1) C0 (W=2048) & C2 (W=4096)
        c0_recs, c0_sum = RRUN.run_single_qa_pass(
            qwen, ctx_p, smoke_idx, ret["wm2k"], ret["ret_sec_per_q"], "smoke_c0", 2048,
            max_bs=4, max_tokens_batch=12000, chunk_size=32,
        )
        c2_recs, c2_sum = RRUN.run_single_qa_pass(
            qwen, ctx_p, smoke_idx, ret["wm4k"], ret["ret_sec_per_q"], "smoke_c2", 4096,
            max_bs=4, max_tokens_batch=12000, chunk_size=32,
        )
        c0_by_qid = {r["qid"]: r for r in c0_recs}

        # 2) Stage A 감사
        aud_recs, aud_by_qi, aud_stats = RRUN.run_stage_a_audit(qwen, ctx_p, smoke_idx, c0_by_qid, ret["wm2k"])

        # 3) P3 single_hybrid & beam2_hybrid (스모크에서는 전 3문항 강제 재회수/2차 독해 경로 검증)
        anc_by_qi = {}
        for qi in smoke_idx:
            anc, _ = R3.select_anchor_pool(aud_by_qi[qi], aud_by_qi[qi]["cited_pool_idxs"], ctx_p.ntok, max_anchor_tokens=900)
            anc_by_qi[qi] = anc

        p3_smoke = {}
        peak_alloc_max = max(c0_sum["peak_allocated_mib"], c2_sum["peak_allocated_mib"], aud_stats["peak_allocated_mib"])
        for mode in ("single_hybrid", "beam2_hybrid"):
            pools_p2 = {}
            for qi in smoke_idx:
                p2, u2 = R3.re_retrieve_missing_link(
                    ctx_p, scorer, qi, ret["wm2k"][qi][0], anc_by_qi[qi],
                    aud_by_qi[qi]["missing_query"], ret["q0_by_qi"][qi],
                    mode=mode, alpha=0.3, budget=2048, verified_steps=aud_by_qi[qi].get("verified_steps"),
                )
                assert u2 <= 2048
                pools_p2[qi] = (p2, u2)
            cand, p2_alloc, _ = RRUN._run_pass2_generation(
                qwen, ctx_p, smoke_idx, pools_p2,
                prompt_fn=lambda qi, blocks: M2.build_final_prompt(ctx_p.qs[qi]["question"], blocks),
                max_bs=4, max_tokens_batch=12000, chunk_size=32,
            )
            recs_vu, a2_alloc, _, n_a2 = RRUN._assemble_p3_records(
                qwen, ctx_p, smoke_idx, c0_by_qid, ret["wm2k"], aud_by_qi, cand,
                policy="verified_upgrade", extra_prefix_by_qi=anc_by_qi,
                cond_name="smoke_" + mode, ret_sec_per_q=ret["ret_sec_per_q"],
            )
            peak_alloc_max = max(peak_alloc_max, p2_alloc, a2_alloc)
            p3_smoke[mode] = {
                "json_ok_pct": float(np.mean([r["json_ok"] for r in recs_vu])) * 100.0,
                "n_audit2": n_a2,
                "p2_alloc_mib": p2_alloc,
            }

        out.update({
            "c0_json_ok_pct": c0_sum["overall"]["json_ok"],
            "c2_json_ok_pct": c2_sum["overall"]["json_ok"],
            "c2_alloc_mib": c2_sum["peak_allocated_mib"],
            "stage_a_json_ok_pct": aud_stats["stage_a_json_ok_pct"],
            "stage_a_trigger_pct": aud_stats["trigger_rate_pct"],
            "p3_smoke": p3_smoke,
            "peak_allocated_max_mib": peak_alloc_max,
        })
    finally:
        ml.close()
        qwen.close()
        torch.cuda.empty_cache()
    print("CHILD_JSON " + json.dumps(out, ensure_ascii=False, default=str))


def run_gpu_smoke():
    p = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--gpu_child"],
        capture_output=True, text=True, encoding="utf8", cwd=P3_CODE_DIR,
    )
    lines = [l for l in p.stdout.splitlines() if l.startswith("CHILD_JSON ")]
    if p.returncode != 0 or not lines:
        check("GPU 스모크 자식 정상 종료", False, (p.stderr or "")[-1200:] + (p.stdout or "")[-500:])
        return
    out = json.loads(lines[0][len("CHILD_JSON "):])
    check("GPU 스모크(probe 3문항): C2 + Stage A + P3(single/beam2) E2E 정상 & JSON 유효",
          out["c0_json_ok_pct"] >= 66.0 and out["c2_json_ok_pct"] >= 66.0 and out["stage_a_json_ok_pct"] >= 66.0,
          out)
    check("GPU 스모크: peak_allocated_mib < 14,336 MiB (14 GiB)",
          out["peak_allocated_max_mib"] < 14336.0, out["peak_allocated_max_mib"])
    time.sleep(2)
    after = E.gpu_memory_used_mib()
    procs = E.gpu_compute_procs()
    check("GPU 메모리 해제(nvidia-smi 0 MiB, 컴퓨트 프로세스 0)", after <= 50 and not procs,
          {"after_mib": after, "procs": procs})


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
    for fn in (test_env_and_isolation, test_parse_audit_guards, test_anchor_and_extra_prefix,
               test_re_retrieve_and_bm25_query, test_scoring_and_decision_flags, test_accept_policy_cpu):
        try:
            fn()
        except Exception:
            import traceback
            check(fn.__name__ + " 실행 오류 없음", False, traceback.format_exc()[-1200:])

    if args.gpu_smoke:
        run_gpu_smoke()

    RESULT["_summary"] = {"fails": FAILS, "seconds": round(time.time() - t0, 2)}
    out_name = "VERIFY_S3P3_GPU.json" if args.gpu_smoke else "VERIFY_S3P3_CPU.json"
    E.jdump(RESULT, E.WORK_D + "/" + out_name)
    print("=== 실패 %d건 %s (%.1fs) ===" % (len(FAILS), FAILS, time.time() - t0))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
