"""Sprint 3 Phase 1 사전 검증 스크립트 (verify_s3p1.py).

모드:
  python verify_s3p1.py --cpu-only   : GPU/holdout 미사용 구문·프롬프트·파서·예산·투표·체크포인트 재개 검증
  python verify_s3p1.py --gpu-smoke  : (GPU 유휴 확인 후) 소표본 E2E + W=64K 게이트 검증 + GPU 0 MiB 확인
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

S3P1_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
S2_CODE_DIR = os.path.abspath(S3P1_CODE_DIR + "/../working_memory_s2").replace("\\", "/")
for _p in (S3P1_CODE_DIR, S2_CODE_DIR):
    if _p not in sys.path:
        sys.path.append(_p)
if sys.path[0] != S3P1_CODE_DIR:
    sys.path.insert(0, S3P1_CODE_DIR)

import env_setup as E

RESULT = {}
FAILS = []


def check(name, ok, detail=""):
    RESULT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


def test_prompts_and_lenient_a():
    import s3p1_p1b_prompts as P1B

    pr, pf = P1B.build_p1b_prompt("Where was Bob born?", [("P0001", "Bob", "Bob was born in Lyon.")])
    out = P1B.parse_p1b_output(
        pf,
        '{"source": "P0001", "fact": "Bob was born in Lyon."}], "answer": "Lyon", "confidence": 92, "citations": ["P0001"]}'
    )
    check("P1b 프롬프트 및 유효 JSON + confidence 파서",
          out["json_ok"] and out["answer"] == "Lyon" and out["confidence"] == 92 and out["citations"] == ["P0001"],
          out)

    # 이스케이프 따옴표 + 256토큰 절단 복구(Lenient-A)
    out_esc = P1B.parse_p1b_output(
        pf,
        '{"source": "P0001", "fact": "f"}], "answer": "The \\"Great\\" Wall", "confidence": 85, "citations": ["P0001"'
    )
    check("P1b Lenient-A 이스케이프 따옴표/절단 복구",
          (not out_esc["json_ok"]) and out_esc["answer"] == 'The "Great" Wall' and out_esc["confidence"] == 85,
          out_esc)

    # confidence 누락 시 기본값 50 (0.5)
    out_nc = P1B.parse_p1b_output(pf, '{"source": "P0001", "fact": "f"}], "answer": "Tarsa", "citations": ["P0001"]}')
    check("P1b confidence 누락 기본값 50", out_nc["json_ok"] and out_nc["confidence"] == 50, out_nc)


def test_runner_helpers_and_resume():
    import s3p1_runner as R3
    no_exp = "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    check("expandable_segments 미설정 및 MAX_NEW_TOKENS=256",
          no_exp and R3.MAX_NEW_TOKENS == 256,
          {"no_exp": no_exp, "max_new_tokens": R3.MAX_NEW_TOKENS})

    check("P1a 배치 규약 (<=8K:8/12k, 16K:2/20k, >=32K:1)",
          R3.batch_cfg_for_budget(512) == (8, 12000)
          and R3.batch_cfg_for_budget(8192) == (8, 12000)
          and R3.batch_cfg_for_budget(16384) == (2, 20000)
          and R3.batch_cfg_for_budget(32000) == (1, 70000)
          and R3.batch_cfg_for_budget(64000) == (1, 70000))

    with tempfile.TemporaryDirectory() as td:
        p = td + "/test_raw.jsonl"
        recs = [{"qid": "q1", "v": 1}, {"qid": "q2", "v": 2}]
        E.write_jsonl(recs, p)
        hit = R3.load_raw_if_complete(p, ["q1", "q2"])
        miss_len = R3.load_raw_if_complete(p, ["q1", "q2", "q3"])
        miss_qid = R3.load_raw_if_complete(p, ["q1", "q9"])
        check("P1a 체크포인트 디스크 재개 검증(행수·qid 일치/불일치)",
              hit is not None and len(hit) == 2 and miss_len is None and miss_qid is None)

        p1b_p = td + "/p1b.jsonl"
        p1b_recs = [{"qid": "q1", "chain_rank": k} for k in range(4)]
        E.write_jsonl(p1b_recs, p1b_p)
        hit_b = R3.load_p1b_raw_if_complete(p1b_p, [("q1", k) for k in range(4)])
        miss_b = R3.load_p1b_raw_if_complete(p1b_p, [("q1", k) for k in range(3)])
        check("P1b 체인 체크포인트 디스크 재개 검증", hit_b is not None and miss_b is None)

    # _generate_chunked 청크 분할 검증 (budget>=4096 -> 32, 그 외 -> 64)
    class DummyReader:
        def __init__(self):
            self.calls = []

        def generate(self, prompts, max_new_tokens, max_bs, max_tokens_batch):
            self.calls.append(len(prompts))
            return [p + "_out" for p in prompts], [10] * len(prompts), [0.1] * len(prompts)

    dr = DummyReader()
    o1, _, _ = R3._generate_chunked(dr, ["p%d" % i for i in range(70)], 256, 8, 12000, chunk_size=32)
    dr2 = DummyReader()
    o2, _, _ = R3._generate_chunked(dr2, ["p%d" % i for i in range(70)], 256, 8, 12000, chunk_size=64)
    check("_generate_chunked 청크 분할(32/64) 및 출력 순서 보존",
          dr.calls == [32, 32, 6] and dr2.calls == [64, 6] and len(o1) == 70 and o1[69] == "p69_out" and o2[69] == "p69_out",
          {"calls_32": dr.calls, "calls_64": dr2.calls})


def test_sonnet_modules_if_ready():
    """sonnet-eng 모듈(s3p1_data_retrieval, s3p1_metrics)이 준비되면 인터페이스/CPU 논리 통합 검증."""
    dr_path = S3P1_CODE_DIR + "/s3p1_data_retrieval.py"
    m3_path = S3P1_CODE_DIR + "/s3p1_metrics.py"
    if not (os.path.exists(dr_path) and os.path.exists(m3_path)):
        print("INFO sonnet-eng 모듈(s3p1_data_retrieval.py / s3p1_metrics.py) 대기 중 — 통합 검사는 도착 후 수행")
        return
    import s2_data as D2
    import s3p1_data_retrieval as DR
    import s3p1_metrics as M3
    import s3p1_runner as R3

    # probe_dev로 pack_unified_wm 및 build_chain_slots 예산·순서 검증 (holdout 미접근)
    qs, paras, sub = D2.load_ds("probe", allow_holdout=False)
    ctx = D2.S2Ctx("probe", qs, paras, sub)
    q0_row = np.linspace(1.0, 0.0, ctx.N)
    chains = [((1, 2, 3, 4), -1.0), ((1, 5, 6, 7), -2.0), ((8, 9, 10, 11), -3.0), ((12, 13, 14, 15), -4.0)]
    for w in (512, 1024, 2048, 4096, 8192):
        sel, pas_tok = DR.pack_unified_wm(ctx, 0, chains, q0_row, w)
        real_tok = sum(int(ctx.ntok[p]) for p in sel)
        check(f"pack_unified_wm 예산 준수 (W={w})",
              len(sel) == len(set(sel)) and real_tok == pas_tok and pas_tok <= w,
              {"n_paras": len(sel), "pas_tok": pas_tok})

    slots = DR.build_chain_slots(ctx, 0, chains, K=4)
    check("build_chain_slots K=4 슬롯 구조",
          len(slots) == 4 and all(len(s["pool_idxs"]) <= 4 for s in slots))

    # P1b 투표 집계 및 Lenient-A 통합 검사 (유효 JSON 및 깨진/절단 폴백 모두 검증)
    la_ok, ok_la = M3.extract_lenient_a('{"facts": [', '{"source":"P0001","fact":"x"}], "answer": "Paris\\"s"}')
    la_fb, ok_fb = M3.extract_lenient_a('{"facts": [', '{"source":"P0001","fact":"x"}], "answer": "Paris\\"s", "citations": ["P0001"')
    check("s3p1_metrics.extract_lenient_a 동작(유효 JSON + 절단 이스케이프 폴백)",
          la_ok == 'Paris"s' and ok_la is True and la_fb == 'Paris"s' and ok_fb is False,
          ((la_ok, ok_la), (la_fb, ok_fb)))

    q_toy = {"qid": "qt", "hop": 2, "comp": "C1", "answer": "Paris", "aliases": [], "chain_pool": [1, 2]}
    chain_res = [
        {"chain_rank": 0, "beam_logprob": -1.0, "answer_pred": "unknown", "confidence": 10, "citations": []},
        {"chain_rank": 1, "beam_logprob": -1.5, "answer_pred": "Paris", "confidence": 90, "citations": ["P0001"]},
        {"chain_rank": 2, "beam_logprob": -2.0, "answer_pred": "Paris", "confidence": 85, "citations": ["P0001"]},
        {"chain_rank": 3, "beam_logprob": -2.5, "answer_pred": "Lyon", "confidence": 40, "citations": ["P0001"]},
    ]
    agg = M3.aggregate_p1b_chains(q_toy, chain_res)
    check("s3p1_metrics.aggregate_p1b_chains 투표(unknown 제외·과반 채택·불일치)",
          agg["p1b_vote_majority"]["answer"] == "Paris"
          and agg["p1b_vote_weighted"]["answer"] == "Paris"
          and agg["disagreement"] is True,
          agg)

    # s3p1_runner 구문 및 import 검증
    check("s3p1_runner 임포트 완료", hasattr(R3, "build_final_summary"))


def gpu_smoke_child():
    import s2_data as D2
    import s2_reader as P2
    import s3p1_data_retrieval as DR
    import s3p1_runner as R3

    # 본 산출물 raw/ 오염 방지를 위해 스모크 전용 하위 디렉터리로 격리
    smoke_dir = R3.S3P1_WORK + "/smoke"
    R3.S3P1_WORK = smoke_dir
    R3.RAW_DIR = smoke_dir + "/raw"
    R3.CACHE_DIR = smoke_dir + "/cache"
    os.makedirs(R3.RAW_DIR, exist_ok=True)
    os.makedirs(R3.CACHE_DIR, exist_ok=True)

    qs, paras, sub = D2.load_ds("probe", allow_holdout=False)
    ctx = D2.S2Ctx("probe", qs, paras, sub)
    smoke_idx = D2.select_smoke_3(qs)
    scache = R3.CACHE_DIR + "/smoke_mdr.pkl"
    mdr_cache = DR.precompute_1m_mdr(ctx, smoke_idx, cache_path=scache)
    mdr_cache2 = DR.precompute_1m_mdr(ctx, smoke_idx, cache_path=scache)
    assert mdr_cache2.get("from_cache") is True
    reader = P2.QwenReader()
    out = {"mdr_cache_roundtrip": True}
    try:
        r512, s512 = R3.run_p1a_subset(
            reader, ctx, smoke_idx, mdr_cache["chains_by_q"], mdr_cache["q0_sim_by_qi"], 0.01, 512, "smoke_w512"
        )
        r2048, s2048 = R3.run_p1a_subset(
            reader, ctx, smoke_idx, mdr_cache["chains_by_q"], mdr_cache["q0_sim_by_qi"], 0.01, 2048, "smoke_w2048"
        )
        agg_r, sums, diag = R3.run_p1b_chains(reader, ctx, smoke_idx, mdr_cache["chains_by_q"], 0.01)
        # 64K 1문항 물리 안전 게이트 경로 스모크 (OOM 발생 시에도 안전 처리 확인)
        gate_64k_ok = False
        gate_64k_alloc = 0.0
        gate_64k_oom = False
        try:
            _, s64 = R3.run_p1a_subset(
                reader, ctx, smoke_idx[:1], mdr_cache["chains_by_q"], mdr_cache["q0_sim_by_qi"],
                0.01, 64000, "smoke_w64000"
            )
            gate_64k_alloc = float(s64.get("peak_allocated_mib") or 0.0)
            gate_64k_ok = gate_64k_alloc < R3.GATE_64K_MIB
        except Exception as ex:
            if "out of memory" in str(ex).lower():
                gate_64k_oom = True
            else:
                raise
        out["w512"] = s512["overall"]
        out["w2048"] = s2048["overall"]
        out["p1b_maj"] = sums["p1b_vote_majority"]["overall"]
        out["p1b_diag"] = diag
        out["smoke_64k"] = {"passed_lt_28gib": gate_64k_ok, "oom": gate_64k_oom, "peak_allocated_mib": gate_64k_alloc}
    finally:
        reader.close()
    print("CHILD_JSON " + json.dumps(out, ensure_ascii=False, default=str))


def run_gpu_smoke():
    p = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--gpu_child"],
        capture_output=True, text=True, encoding="utf8", cwd=S3P1_CODE_DIR
    )
    line = [l for l in p.stdout.splitlines() if l.startswith("CHILD_JSON ")]
    check("P1 GPU 스모크 자식 프로세스 정상 종료", p.returncode == 0 and bool(line),
          (p.stderr or "")[-1000:] if not line else line[0][len("CHILD_JSON "):][:500])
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
    for fn in (test_prompts_and_lenient_a, test_runner_helpers_and_resume, test_sonnet_modules_if_ready):
        try:
            fn()
        except Exception:
            import traceback
            check(fn.__name__ + " 실행 오류 없음", False, traceback.format_exc()[-1200:])

    if args.gpu_smoke:
        run_gpu_smoke()

    RESULT["_summary"] = {"fails": FAILS, "seconds": time.time() - t0}
    out_dir = E.D_ROOT + "/working_memory_s3_p1"
    os.makedirs(out_dir, exist_ok=True)
    out_name = "VERIFY_S3P1_GPU.json" if args.gpu_smoke else "VERIFY_S3P1_CPU.json"
    E.jdump(RESULT, out_dir + "/" + out_name)
    print("=== 실패 %d건 %s (%.1fs) ===" % (len(FAILS), FAILS, time.time() - t0))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
