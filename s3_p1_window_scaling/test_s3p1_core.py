"""s3p1_data_retrieval.py / s3p1_metrics.py CPU 단위 검증 (GPU·holdout 문항 열람 없음).

실행: python test_s3p1_core.py [--skip-mdr]   (종료 코드 0=전부 통과)
"""
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

S3P1_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for _p in (S3P1_CODE_DIR, S3P1_CODE_DIR + "/../working_memory_s2"):
    _p = os.path.abspath(_p).replace("\\", "/")
    if _p not in sys.path:
        sys.path.append(_p)
if sys.path[0] != S3P1_CODE_DIR:
    sys.path.insert(0, S3P1_CODE_DIR)

import numpy as np

import env_setup as E
import s3p1_data_retrieval as DR
import s3p1_metrics as M3

RESULT, FAILS = {}, []


def check(name, ok, detail=""):
    RESULT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:300] if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


def toy_ctx(ntok, nq=1):
    ntok = np.asarray(ntok, dtype=np.int64)
    N = len(ntok)
    return SimpleNamespace(ntok=ntok, N=N, cand={"1m": np.ones((nq, N), dtype=bool)},
                           paras=[{"title": "T%d" % i, "text": "text %d" % i, "h": "h%d" % i, "ntok": int(ntok[i])}
                                  for i in range(N)])


def test_lenient():
    la = M3.extract_lenient_a
    cases = [
        ('{"facts": [', '{"source":"P0001","fact":"x"}], "answer": "Paris", "citations": ["P0001"]}', "Paris", True),
        ('{"facts": [', '{"source":"P0001","fact":"x"}], "answer": "Paris\\"s"}', 'Paris"s', True),
        ('{"facts": [', '{"source":"P0001","fact":"x"}], "answer": "Pa\\\\"s", "citations": []}', "Pa", False),
        ('{"facts": [', 'x"}], "answer": "Alice Smith", "citations": ["P00', "Alice Smith", False),
        ('{"facts": [', 'x"}], "answer": "unclosed answer', "unclosed answer", False),
        ('{"facts": [', 'x"}], "answer": \'Single Q\', "c": []', "Single Q", False),
        ('{"facts": [', 'x"}], "answer": 1802, "citations": []', "1802", False),
        ('', "Answer: Berlin\nbecause", "Berlin", False),
        ('{"facts": [], "answer": "', 'Paris", "citations": []}', "Paris", True),
        ('{"facts": [', 'only truncated fact text that never reaches', "", False),
    ]
    for i, (pf, gen, exp, ok_exp) in enumerate(cases):
        a, ok = la(pf, gen)
        check("Lenient-A 사례 %d" % i, (exp in a if exp else a == "") and ok is ok_exp, (a, ok))
    # 정답 비참조: 시그니처에 정답 인자 없음
    import inspect
    check("Lenient-A 는 정답을 참조하지 않음", list(inspect.signature(la).parameters) == ["prefill", "gen_text"])


def chain_res(rank, lp, ans, conf=None, cites=("P0001",)):
    r = {"chain_rank": rank, "beam_logprob": lp, "answer_pred": ans, "citations": list(cites)}
    if conf is not None:
        r["confidence"] = conf
    return r


def test_aggregate():
    q = {"qid": "q", "hop": 2, "comp": "C1", "answer": "Paris", "aliases": ["City of Light"], "chain_pool": [1, 2]}
    A = M3.aggregate_p1b_chains
    g = A(q, [chain_res(0, -1.0, "unknown", 10), chain_res(1, -1.5, "Paris", 90), chain_res(2, -2.0, "paris", 85),
              chain_res(3, -2.5, "Lyon", 40)])
    check("투표: unknown 제외·정규화 합산 과반·불일치", g["p1b_vote_majority"]["answer"] in ("Paris", "paris")
          and g["p1b_vote_majority"]["em"] == 1.0 and g["disagreement"] is True and g["is_convergent"] is False
          and g["n_valid"] == 3 and g["distinct_valid"] == 2, g)
    check("top1 은 빔 1위 체인(무효 답이어도 그대로)", g["p1b_top1_chain"]["answer"] == "unknown" and g["p1b_top1_chain"]["em"] == 0.0)
    g2 = A(q, [chain_res(0, -1.0, "Paris"), chain_res(1, -1.2, "Paris"), chain_res(2, -1.3, "Paris"), chain_res(3, -9, "Lyon")])
    check("합의(>=3/4) 판정과 불일치 동시 성립 가능", g2["is_convergent"] is True and g2["disagreement"] is True and g2["top_vote_count"] == 3)
    g3 = A(q, [chain_res(i, -1.0 - i, "Paris", 80) for i in range(4)])
    check("만장일치: 불일치 False, 합의 True", g3["disagreement"] is False and g3["is_convergent"] is True)
    g4 = A(q, [chain_res(i, -1.0 - i, "unknown", 5) for i in range(4)])
    check("전부 무효면 unknown, 불일치 False", g4["p1b_vote_majority"]["answer"] == "unknown"
          and g4["p1b_vote_weighted"]["answer"] == "unknown" and g4["disagreement"] is False and g4["is_convergent"] is False)
    # 동률(2:2): 최고 beam_logprob 쪽 채택
    g5 = A(q, [chain_res(0, -5.0, "Lyon"), chain_res(1, -1.0, "Paris"), chain_res(2, -2.0, "Paris"), chain_res(3, -6.0, "Lyon")])
    check("동률은 최고 빔 점수 후보 채택", g5["p1b_vote_majority"]["answer"] == "Paris")
    g5b = A(q, [chain_res(0, -1.0, "Lyon"), chain_res(1, -5.0, "Paris"), chain_res(2, -6.0, "Paris"), chain_res(3, -2.0, "Lyon")])
    check("동률은 최고 빔 점수 후보 채택(반대)", g5b["p1b_vote_majority"]["answer"] == "Lyon")
    # 가중 투표가 다수결과 달라지는 사례
    g6 = A(q, [chain_res(0, -0.1, "Paris", 95), chain_res(1, -8.0, "Lyon", 99), chain_res(2, -8.5, "Lyon", 99),
               chain_res(3, -9.0, "Lyon", 99)])
    check("가중 투표 ≠ 다수결 사례(상위 체인·고신뢰 우세)", g6["p1b_vote_majority"]["answer"] == "Lyon"
          and g6["p1b_vote_weighted"]["answer"] == "Paris", (g6["p1b_vote_majority"], g6["p1b_vote_weighted"]))
    # 신뢰도 누락 → 0.5 기본값, 입력 순서 무관
    g7 = A(q, [chain_res(3, -2.0, "Lyon"), chain_res(0, -1.0, "Paris"), chain_res(1, -1.1, "Lyon"), chain_res(2, -9, "Paris")])
    g7b = A(q, list(reversed([chain_res(3, -2.0, "Lyon"), chain_res(0, -1.0, "Paris"), chain_res(1, -1.1, "Lyon"), chain_res(2, -9, "Paris")])))
    check("체인 입력 순서와 무관한 결정적 집계", g7["p1b_vote_majority"]["answer"] == g7b["p1b_vote_majority"]["answer"]
          and g7["p1b_top1_chain"]["answer"] == "Paris")
    # 별칭 EM
    g8 = A(q, [chain_res(0, -1.0, "City of Light"), chain_res(1, -2.0, "City of Light")])
    check("별칭(aliases) 정규화 EM", g8["p1b_vote_majority"]["em"] == 1.0)


def test_pack():
    # 장난감: 문단 토큰 100씩 20개, 체인 문단은 앞쪽
    ctx = toy_ctx([100] * 20)
    chains = [((0, 1, 2, 3), -1.0), ((0, 1, 4, 5), -2.0), ((6, 7, 8, 9), -3.0), ((10, 11, 12, 13), -4.0)]
    q0 = np.linspace(1.0, 0.0, 20)
    for W in (512, 1024, 2048):
        sel, tok = DR.pack_unified_wm(ctx, 0, chains, q0, W)
        check("pack: 예산·중복 없음 (W=%d)" % W, len(sel) == len(set(sel)) and tok == 100 * len(sel) and tok <= W, (len(sel), tok))
    sel, tok = DR.pack_unified_wm(ctx, 0, chains, q0, 512)
    check("pack: W=512 → 최고 체인 우선 [0,1,2,3] 뒤 체인2 [4,5] 일부", sel[:4] == [0, 1, 2, 3] and sel[4] == 4 and tok == 500, sel)
    # 입력 체인이 정렬되지 않아도 점수순
    sel_u, _ = DR.pack_unified_wm(ctx, 0, list(reversed(chains)), q0, 512)
    check("pack: 체인 입력 순서 무관(점수 내림차순 정렬)", sel_u == sel)
    # 건너뛰기(continue): 큰 문단은 건너뛰고 뒤의 작은 문단 채택
    ctx2 = toy_ctx([100, 450, 60, 70, 80, 90, 95, 40])
    sel2, tok2 = DR.pack_unified_wm(ctx2, 0, [((0, 1, 2, 3), -1.0)], np.zeros(8), 300)
    check("pack: 초과 문단 건너뛰고 이후 문단 채택", sel2 == [0, 2, 3] and tok2 == 230, (sel2, tok2))
    # q0 보충: 체인 비어 있을 때 q0 내림차순
    q0b = np.array([0.1, 0.9, 0.5, 0.7, 0.3, 0.2, 0.8, 0.6])
    sel3, tok3 = DR.pack_unified_wm(ctx2, 0, [], q0b, 300)
    check("pack: 체인 없을 때 q0_sim 내림차순 채움(큰 문단 건너뜀, used>=W-100 종료)", sel3 == [6, 3, 7] and tok3 == 205, (sel3, tok3))
    # 종료 규칙: used >= W-100 이면 보충 종료
    ctx4 = toy_ctx([100] * 30)
    sel4, tok4 = DR.pack_unified_wm(ctx4, 0, [], np.linspace(1, 0, 30), 1000)
    check("pack: 보충은 used>=W-100 에서 종료(900)", tok4 == 900 and sel4 == list(range(9)), (tok4, len(sel4)))
    # W 가 작은 경우
    sel5, tok5 = DR.pack_unified_wm(ctx4, 0, chains, np.linspace(1, 0, 30), 50)
    check("pack: W<문단토큰이면 빈 작업기억", sel5 == [] and tok5 == 0)
    # 실제 probe 컨텍스트(문단 토큰 실측)로 전 W 예산 준수
    import s2_data as D2
    qs, paras, sub = D2.load_ds("probe", allow_holdout=False)
    ctx = D2.S2Ctx("probe", qs, paras, sub)
    rs = np.random.RandomState(0)
    ok_all, fill_ratio = True, []
    for W in (512, 1024, 2048, 4096, 8192, 16384, 32000, 64000):
        for _ in range(5):
            ch = [(tuple(int(x) for x in rs.choice(ctx.N, 4, replace=False)), -float(i + 1)) for i in range(4)]
            row = rs.rand(ctx.N)
            sel, tok = DR.pack_unified_wm(ctx, 0, ch, row, W)
            real = int(sum(int(ctx.ntok[p]) for p in sel))
            ok_all &= (real == tok and tok <= W and len(set(sel)) == len(sel))
            fill_ratio.append(tok / W)
    check("pack: probe 실측 토큰으로 전 W(0.5K~64K) 예산 준수·중복 없음", ok_all, {"min_fill": round(min(fill_ratio), 3)})
    check("pack: 충전율 하한(>=0.80)", min(fill_ratio) >= 0.80, round(min(fill_ratio), 3))


def test_slots():
    ctx = toy_ctx([100 + i for i in range(30)])
    chains = [((5, 6, 7, 8), -3.0), ((1, 2, 3, 4), -1.0), ((9, 10, 11, 12), -2.0), ((13, 14, 15, 16), -4.0), ((17, 18, 19, 20), -5.0)]
    slots = DR.build_chain_slots(ctx, 0, chains, K=4)
    check("slots: K=4, 점수순 rank, hop1→hop4 순서", len(slots) == 4 and [s["chain_rank"] for s in slots] == [0, 1, 2, 3]
          and slots[0]["pool_idxs"] == [1, 2, 3, 4] and slots[1]["pool_idxs"] == [9, 10, 11, 12], [s["pool_idxs"] for s in slots])
    s0 = slots[0]
    check("slots: blocks 와 pool_idxs 정렬·pid 부여·토큰 합", [b[0] for b in s0["blocks"]] == ["P0001", "P0002", "P0003", "P0004"]
          and [b[1] for b in s0["blocks"]] == ["T1", "T2", "T3", "T4"] and s0["passage_tokens"] == sum(101 + i for i in range(4)))
    check("slots: beam_logprob 보존", slots[0]["beam_logprob"] == -1.0 and slots[3]["beam_logprob"] == -4.0)
    check("slots: 5번째 체인은 제외(K=4)", all(17 not in s["pool_idxs"] for s in slots))
    few = DR.build_chain_slots(ctx, 0, chains[:2], K=4)
    check("slots: 체인이 K 미만이면 있는 만큼", len(few) == 2)


def mkrec(qid, hop, comp, f1, em=None, **kw):
    r = {"qid": qid, "hop": hop, "comp": comp, "f1": f1, "em": f1 if em is None else em, "sup_em": 0.0, "sup_f1": 0.0,
         "sup_prec": 0.0, "sup_rec": 0.0, "joint_em": 0.0, "active_wm_sup_rec": 0.5, "active_wm_sup_prec": 0.5,
         "active_wm_complete": 0.0, "opened_sup_rec": 0.5, "opened_complete": 0.0, "json_ok": True,
         "active_prompt_tokens": 1000, "final_prompt_tokens": 1000, "total_seconds": 1.0}
    r.update(kw)
    return r


def test_aggregate_and_bootstrap():
    recs = [mkrec("q%d" % i, 2 + i % 3, "C%d" % (i % 4), 1.0 if i % 2 == 0 else 0.0, attn_flops_proxy=1000 ** 2,
                  theoretical_kv_mib=144.0 * 1000 / 1024, passage_tokens=700, f1_strict=0.5, em_strict=0.0) for i in range(12)]
    mem = {"q%d" % i: (1.0 if i < 3 else 0.0) for i in range(12)}
    s = M3.score_and_aggregate(recs, mem_map=mem, peak_alloc_mib=100.0, peak_res_mib=200.0, extra={"cond_tag": "t"})
    ov = s["overall"]
    check("score_and_aggregate: 기본 지표·추가 지표", abs(ov["ans_f1"] - 50.0) < 1e-9 and ov["mean_attn_flops_proxy"] == 1e6
          and abs(ov["mean_theoretical_kv_mib"] - 144.0 * 1000 / 1024) < 1e-9 and ov["mean_passage_tokens"] == 700
          and abs(ov["ans_f1_strict"] - 50.0) < 1e-9 and s["peak_allocated_mib"] == 100.0 and s["cond_tag"] == "t", ov)
    check("score_and_aggregate: 비암기·홉별 슬라이스", s["non_memorized"]["n"] == 9 and "3+4" in s["by_hop"] and s["by_hop"]["3+4"]["n"] == 8
          and "ans_f1_strict" in s["by_hop"]["3+4"])
    # 부트스트랩: qid 로 짝지음(순서 뒤섞임 허용)
    qlist = [{"qid": "q%d" % i, "comp": "C%d" % (i % 4)} for i in range(12)]
    a = [mkrec("q%d" % i, 2, "C%d" % (i % 4), 1.0) for i in range(12)]
    b = [mkrec("q%d" % i, 2, "C%d" % (i % 4), 0.0 if i < 6 else 1.0) for i in range(12)]
    d1 = M3.bootstrap_vs(a, b, qlist, metric="f1", n_boot=2000)
    d2 = M3.bootstrap_vs(list(reversed(a)), list(reversed(b)), qlist, metric="f1", n_boot=2000)
    check("bootstrap_vs: qid 짝짓기·점추정·순서 불변", abs(d1["diff_pp"] - 50.0) < 1e-9 and d1["diff_pp"] == d2["diff_pp"]
          and d1["ci95"] == d2["ci95"] and d1["clusters"] == 4 and d1["metric"] == "f1", d1)
    w, p = M3.compute_w_star({512: 40.0, 1024: 46.0, 2048: 50.0, 4096: 49.5, 8192: 47.0, 32000: 35.0})
    check("W* 정의: 최대 F1 에서 1%p 이내 최소 W", (w, p) == (2048, 2048))
    w2, p2 = M3.compute_w_star({512: 40.0, 1024: 49.2, 2048: 50.0, 4096: 49.9})
    check("W* 정의: 1024 가 0.8%p 이내면 W*=1024", (w2, p2) == (1024, 2048))
    check("역U자 판정: CI 상한<0 만 확정", M3.inverse_u_decision({"ci95": [-9.0, -0.1]}) and not M3.inverse_u_decision({"ci95": [-9.0, 0.5]}))


def test_ctx_and_cache(skip_mdr):
    # N_120 이 S2 의 기록과 동일한지(메타데이터만 비교, 문항·정답 미열람)
    fr_path = E.D_ROOT + "/working_memory_s2/final/FINAL_RESULT.json"
    ref = None
    if os.path.exists(fr_path):
        fr = json.load(open(fr_path, encoding="utf8"))
        def find(o):
            if isinstance(o, dict):
                if "n_120_qids" in o:
                    return o["n_120_qids"]
                for v in o.values():
                    r = find(v)
                    if r is not None:
                        return r
            return None
        ref = find(fr)
    ctx, n120, allidx = DR.load_s3p1_ctx()
    got = [ctx.qs[i]["qid"] for i in n120]
    hops = {h: sum(1 for i in n120 if ctx.qs[i]["hop"] == h) for h in (2, 3, 4)}
    check("load_s3p1_ctx: 600문항·N_120(30/50/40) 구성", len(allidx) == 600 and len(n120) == 120 and hops == {2: 30, 3: 50, 4: 40}, hops)
    check("load_s3p1_ctx: N_120 qid 집합이 S2 FINAL_RESULT n_120_qids 와 동일", ref is not None and sorted(ref) == sorted(got),
          "ref 없음" if ref is None else len(ref))
    del ctx
    if skip_mdr:
        return
    import s2_data as D2
    qs, paras, sub = D2.load_ds("probe", allow_holdout=False)
    pctx = D2.S2Ctx("probe", qs, paras, sub)
    smoke = D2.select_smoke_3(qs)
    tmp = tempfile.mkdtemp(dir=E.WORK_D + "/cache/tmp")
    cp = tmp + "/mdr_cache.pkl"
    t0 = time.time()
    out = DR.precompute_1m_mdr(pctx, smoke, cache_path=cp, device="cpu")
    sec = time.time() - t0
    ok = all(len(out["chains_by_q"][qi]) == 4 and all(len(p) == 4 and len(set(p)) == 4 for p, _ in out["chains_by_q"][qi])
             for qi in smoke)
    ok &= all(all(out["chains_by_q"][qi][i][1] >= out["chains_by_q"][qi][i + 1][1] for i in range(3)) for qi in smoke)
    ok &= all(out["q0_sim_by_qi"][qi].shape == (pctx.N,) for qi in smoke)
    check("precompute_1m_mdr(CPU): 문항당 체인 4개·깊이 4·점수 내림차순·q0 행", ok, {"sec": round(sec, 1), "ret_sec_per_q": out["ret_sec_per_q"]})
    out2 = DR.precompute_1m_mdr(pctx, smoke, cache_path=cp, device="cpu")
    same = all(out["chains_by_q"][qi] == out2["chains_by_q"][qi] for qi in smoke)
    check("precompute_1m_mdr: 캐시 재적재(from_cache)·동일 결과", out2.get("from_cache") is True and same)
    out3 = DR.precompute_1m_mdr(pctx, smoke[:2], cache_path=cp, device="cpu")
    check("precompute_1m_mdr: 문항 집합이 다르면 캐시 무효화 후 재계산", out3.get("from_cache") is False and set(out3["chains_by_q"]) == set(smoke[:2]))
    # 체인이 풀 인덱스 범위 안이고 q0_sim 으로 채움이 가능한지 end-to-end (probe)
    qi = smoke[0]
    sel, tok = DR.pack_unified_wm(pctx, qi, out["chains_by_q"][qi], out["q0_sim_by_qi"][qi], 2048)
    check("end-to-end: probe MDR 체인→2K 작업기억(예산 준수, 체인 문단 포함)", tok <= 2048 and len(set(sel)) == len(sel)
          and set(out["chains_by_q"][qi][0][0][:2]) <= set(sel), {"tok": tok, "n": len(sel)})
    slots = DR.build_chain_slots(pctx, qi, out["chains_by_q"][qi], K=4)
    check("end-to-end: probe 체인 슬롯 K=4, 슬롯당 <=4문단", len(slots) == 4 and all(len(s["pool_idxs"]) <= 4 for s in slots))


def main():
    t0 = time.time()
    skip_mdr = "--skip-mdr" in sys.argv
    for fn in (test_lenient, test_aggregate, test_pack, test_slots, test_aggregate_and_bootstrap,
               lambda: test_ctx_and_cache(skip_mdr)):
        try:
            fn()
        except Exception:
            import traceback
            check(getattr(fn, "__name__", "test") + " 실행 오류 없음", False, traceback.format_exc()[-1500:])
    RESULT["_summary"] = {"fails": FAILS, "seconds": time.time() - t0}
    out_dir = E.D_ROOT + "/working_memory_s3_p1"
    os.makedirs(out_dir, exist_ok=True)
    E.jdump(RESULT, out_dir + "/TEST_S3P1_CORE_CPU.json")
    print("=== 실패 %d건 %s (%.1fs) ===" % (len(FAILS), FAILS, time.time() - t0))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
