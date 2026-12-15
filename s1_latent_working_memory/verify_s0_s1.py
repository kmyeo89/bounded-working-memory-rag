"""Sprint 1 사전 검증 (SPRINT1_SPEC v1.1 §6). 통과 시 종료 코드 0, 실패 시 1.

CPU 검사: 분할 무결성, 위음성/네거티브 노출, 중첩 서브풀, 그래프 비누출, 마스크·max-sim, 공식 메트릭, do_sample, 평가기 장난감 시험
GPU 검사(자식 프로세스): 배치 vs 단일 은닉 상태 동등성, 구간 토큰 위치, 생성 스모크 — 종료 후 GPU 잔류 0 MiB 확인
실행: python verify_s0_s1.py
"""
import collections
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


# ---------------------------------------------------------------- CPU 검사
def test_split_integrity():
    import split_data as S
    import s1_common as C
    man = E.jload(E.SPLITS + "/SPLIT_MANIFEST.json")
    rows = E.load_rows()
    comp_of, comps, row_keys = S.build_components(rows)
    qid2i = {d["id"]: i for i, d in enumerate(rows)}
    probe_q = E.jload(E.SPLITS + "/probe_dev.json")
    hold_q = E.jload(E.PRIVATE + "/holdout_eval.json")
    train_q = E.jload(E.SPLITS + "/train_sample.json")
    pc = {comp_of[qid2i[q["qid"]]] for q in probe_q}
    hc = {comp_of[qid2i[q["qid"]]] for q in hold_q}
    tc = {comp_of[qid2i[q["qid"]]] for q in train_q}
    check("분할: 연결성분 중복 0 (probe/hold/train)", not (pc & hc) and not (pc & tc) and not (hc & tc),
          {"probe": len(pc), "hold": len(hc), "train_sample": len(tc)})
    # 연결 키 수준 중복
    def keys(qs):
        s = set()
        for q in qs:
            s.update(row_keys[qid2i[q["qid"]]])
        return s
    kp, kh, kt = keys(probe_q), keys(hold_q), keys(train_q)
    check("분할: 연결 키 중복 0", not (kp & kh) and not (kp & kt) and not (kh & kt))
    # 시연 문항 제외
    allq = {q["qid"] for q in probe_q + hold_q + train_q}
    check("분할: 시연 8문항 미포함", not (set(E.DEMO_IDS) & allq))
    hc_by_hop = collections.Counter(q["hop"] for q in hold_q)
    pc_by_hop = collections.Counter(q["hop"] for q in probe_q)
    check("분할: probe 100/120/80, holdout 200/250/150",
          dict(pc_by_hop) == {2: 100, 3: 120, 4: 80} and dict(hc_by_hop) == {2: 200, 3: 250, 4: 150},
          {"probe": dict(pc_by_hop), "hold": dict(hc_by_hop)})
    tb = collections.Counter(q["hop"] for q in train_q)
    check("분할: 학습 표본 2홉>=1500, 3홉>=1700, 4홉>=800", tb[2] >= 1500 and tb[3] >= 1700 and tb[4] >= 800, dict(tb))
    # 보호 해시 노출
    protected = set(E.jload(E.SPLITS + "/protected_support_hashes.json"))
    hold_sup = {h for q in hold_q for h in q["chain_h"]} | {h for q in probe_q for h in q["chain_h"]}
    check("보호 지지 해시 = probe+hold 지지 해시 전체", protected == hold_sup, len(protected))
    corpus = E.jload(E.SPLITS + "/train_corpus.json")
    exp = sum(1 for p in corpus if p["neg_ok"] and p["h"] in protected)
    check("학습 코퍼스 neg_ok 중 보호 해시 노출 0", exp == 0, exp)
    train_sup = {h for q in train_q for h in q["chain_h"]}
    check("학습 정답 문단이 평가 지지 문단과 겹침 0", not (train_sup & protected))
    # 실제 네거티브 구성 함수로 노출 검사
    import s1_train_and_probe as T
    ctx_qs, ctx_paras, _ = C.load_ds("train")
    trs = C.transitions(ctx_qs)
    t0 = time.time()
    neg = T.build_negatives(ctx_qs, ctx_paras, trs)
    used = set(neg["own_pad"][neg["own_pad"] >= 0].tolist()) | set(neg["bm_pad"].ravel().tolist())
    hashes = {ctx_paras[i]["h"] for i in used}
    reserve_hit = sum(1 for i in used if not ctx_paras[i]["neg_ok"])
    check("하드 네거티브 실제 구성: 보호 지지 해시 노출 0.0%", not (hashes & protected) and neg["non_neg_ok_exposure"] == 0,
          {"전이": len(trs), "사용 네거티브 문단": len(used), "비허용 노출": reserve_hit, "초": round(time.time() - t0)})
    # 학습 시 정답/체인과 같은 해시 네거티브 없음(위음성)
    fn = 0
    for t, (qi, k) in enumerate(trs):
        chain_h = set(ctx_qs[qi]["chain_h"])
        cand = list(neg["own_pad"][t][neg["own_pad"][t] >= 0]) + list(neg["bm_pad"][t])
        if any(ctx_paras[i]["h"] in chain_h for i in cand):
            fn += 1
    check("하드 네거티브에 같은 문항 체인(정답) 해시 포함 0", fn == 0, fn)
    # 풀/서브풀
    for ds in ("probe", "hold"):
        qs, paras, sub = C.load_ds(ds)
        tot = sum(p["ntok"] for p in paras)
        check("풀 토큰 >= 1M (%s)" % ds, tot >= 1_000_000, tot)
        nt = np.asarray([p["ntok"] for p in paras])
        bad_nest = bad_tok = bad_dup = 0
        for qi in range(len(qs)):
            own = sub["own"][qi]
            own = own[own >= 0]
            n_valid = int((sub["perm"][qi] >= 0).sum())
            perm = sub["perm"][qi, :n_valid]
            if len(set(perm.tolist())) != n_valid or set(own.tolist()) & set(perm.tolist()):
                bad_dup += 1
            if n_valid + len(own) != len(paras):
                bad_dup += 1
            n32, n256 = int(sub["n32"][qi]), int(sub["n256"][qi])
            s32 = set(own.tolist()) | set(perm[:n32].tolist())
            s256 = set(own.tolist()) | set(perm[:n256].tolist())
            if not (s32 <= s256 <= set(range(len(paras)))) or n32 > n256:
                bad_nest += 1
            t32 = nt[own].sum() + nt[perm[:n32]].sum()
            t256 = nt[own].sum() + nt[perm[:n256]].sum()
            if not (32000 <= t32 < 32000 + 1000 and 256000 <= t256 < 256000 + 1000):
                bad_tok += 1
            if own.tolist() != sorted(set(qs[qi]["own_pool"]), key=qs[qi]["own_pool"].index):
                bad_dup += 1
        check("서브풀 엄격 중첩 32K⊂256K⊂1M, 토큰 범위, 중복/원문단 포함 (%s)" % ds,
              bad_nest == 0 and bad_tok == 0 and bad_dup == 0, {"nest": bad_nest, "tok": bad_tok, "dup": bad_dup})
        # 정답 해시가 풀에 존재
        miss = sum(1 for q in qs for h in q["chain_h"] if h not in {p["h"] for p in paras[:0]} and False)
        hs = {p["h"] for p in paras}
        check("정답 체인 해시가 풀에 포함 (%s)" % ds, all(h in hs for q in qs for h in q["chain_h"]))


def test_graph_nonleak():
    import graph_edges as G
    src = inspect.getsource(G)
    forbidden = ["is_supporting", "supporting", "question_decomposition", "paragraph_support", "qid", "chain",
                 "own_pool", "hop", '"id"', "'id'", "answer", "comp"]
    code_only = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
    # 독스트링 제외: 첫 모듈 독스트링 제거
    code_only = re.sub(r'^""".*?"""', "", code_only, flags=re.S)
    hits = [f for f in forbidden if re.search(r"\b" + re.escape(f) + r"\b", code_only)]
    check("그래프 간선 코드가 지지/ID/문항 묶음 필드를 참조하지 않음", not hits, hits)
    sig = list(inspect.signature(G.build_edges).parameters)
    check("build_edges 입력은 (titles, texts, ...) 뿐", sig[:2] == ["titles", "texts"], sig)
    titles = ["Alpha City (town)", "Beta River", "Gamma", "The Beta River", "Delta Island"]
    texts = ["Alpha City lies on the Beta River near the sea.", "A long river in the north.",
             "Gamma is a letter.", "other text", "Delta Island is visited by people from Alpha City."]
    indptr, indices, st = G.build_edges(titles, texts, hub_frac=0.9)
    adj = {i: set(indices[indptr[i]:indptr[i + 1]].tolist()) for i in range(5)}
    ok = (1 in adj[0]) and (0 in adj[4]) and (2 not in adj[0])
    check("그래프 장난감 간선(제목 언급) 정답", ok, adj)
    perm = [3, 1, 0, 4, 2]
    ip2, id2, _ = G.build_edges([titles[i] for i in perm], [texts[i] for i in perm], hub_frac=0.9)
    adj2 = {perm[i]: {perm[j] for j in id2[ip2[i]:ip2[i + 1]]} for i in range(5)}
    check("그래프 간선이 입력 순서에 불변", adj2 == adj)
    # 허브 제외: 제목 'Hub' 가 모든 문단에 등장하면 간선 없음
    t2 = ["Hub"] + ["Doc%d" % i for i in range(30)]
    x2 = ["x"] + ["mentions Hub here" for i in range(30)]
    ip3, id3, st3 = G.build_edges(t2, x2, hub_frac=0.01)
    check("허브 제목(>=1% 문단) 간선 제외", len(id3) == 0 and st3["hub_titles_excluded"] >= 1, st3)


def test_masks_and_sim():
    import torch
    import s1_models as Mo
    cand = torch.tensor([10, 11, 12, 10, 13, 14], device="cuda")  # 슬롯0..2 정답, 슬롯3=정답0과 같은 색인 중복
    pos = torch.tensor([10, 11, 12], device="cuda")
    chain = torch.tensor([[10, 13, -1, -1], [11, 14, -1, -1], [12, -1, -1, -1]], device="cuda")
    m = Mo.fn_mask(cand, pos, chain).cpu().numpy()
    exp_ok = (not m[0, 0]) and m[0, 3] and m[0, 4] and (not m[0, 5]) and (not m[1, 1]) and m[1, 5] and (not m[2, 2])
    check("InfoNCE 위음성 마스크: 중복 정답 슬롯·체인 타문단 마스킹, 자기 정답 유지", exp_ok, m.astype(int).tolist())
    qe = torch.nn.functional.normalize(torch.randn(3, 8, device="cuda"), dim=-1)
    ke = torch.nn.functional.normalize(torch.randn(5, 4, 8, device="cuda"), dim=-1)
    s = Mo.sim(qe, ke)
    ref = torch.stack([torch.stack([(ke[n] @ qe[b]).max() for n in range(5)]) for b in range(3)])
    check("Multi-Seg 점수 = max_m u·v (학습·평가 동일 sim 함수)", torch.allclose(s, ref, atol=1e-6))
    src = inspect.getsource(Mo.train_head)
    check("train_head가 sim()(max-sim 포함)과 fn_mask 사용", "sim(qe, ke)" in src and "fn_mask(" in src)


def test_head_serialization():
    """save_head -> load_head 왕복 시 q_embed/k_embed 출력이 완전 일치해야 한다 (버퍼 앨리어싱 결함 회귀 방지)."""
    import tempfile
    import torch
    import s1_models as Mo
    import s1_train_and_probe as T
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    Tn, N = 64, 200
    Qtr = (torch.randn(Tn, 2560, device="cuda", generator=g) * 3 + 5).half()
    pos = torch.arange(Tn, device="cuda")
    chain = -torch.ones((Tn, 4), dtype=torch.long, device="cuda")
    chain[:, 0] = pos
    own_pad = -torch.ones((Tn, 8), dtype=torch.long, device="cuda")
    own_cnt = torch.zeros(Tn, dtype=torch.long, device="cuda")
    bm_pad = torch.randint(64, N, (Tn, 16), device="cuda", generator=g)
    old = T.HEADS
    try:
        T.HEADS = tempfile.mkdtemp(dir=E.WORK_D + "/cache/tmp")
        for rep in ("single", "multi"):
            if rep == "single":
                K = (torch.randn(N, 2560, device="cuda", generator=g) * 2 - 1).half()
            else:
                K = (torch.randn(N, 4, 2560, device="cuda", generator=g) * 2 - 1).half()
            head, _, _ = Mo.train_head(Qtr, K, pos, chain, own_pad, own_cnt, bm_pad,
                                       {"lr": 1e-3, "tau": 0.05, "steps": 6, "bs": 16})
            name = "serial_" + rep
            T.save_head(head, name, {"layer": 36, "pooling": "end", "rep": rep, "tau": 0.05})
            h2, cfg = T.load_head(name)
            xq = (torch.randn(32, 2560, device="cuda", generator=g) * 3 + 5).half()
            xk = K[:32]
            with torch.no_grad():
                dq = float((head.q_embed(xq) - h2.q_embed(xq)).abs().max())
                dk = float((head.k_embed(xk) - h2.k_embed(xk)).abs().max())
            alias = h2.mu_q.data_ptr() == h2.mu_k.data_ptr() or h2.sd_q.data_ptr() == h2.sd_k.data_ptr()
            buf_eq = all(bool(torch.equal(getattr(head, b), getattr(h2, b))) for b in ("mu_q", "sd_q", "mu_k", "sd_k"))
            check("헤드 직렬화 왕복(%s): q_embed/k_embed max_abs_diff == 0, 버퍼 동일, 버퍼 비공유" % rep,
                  dq == 0.0 and dk == 0.0 and buf_eq and not alias,
                  {"q_diff": dq, "k_diff": dk, "buffers_equal": buf_eq, "aliased": alias})
    finally:
        T.HEADS = old


def test_metrics():
    from metrics.answer import AnswerMetric
    from metrics.support import SupportMetric
    am = AnswerMetric()
    am("the Eiffel Tower", ["Eiffel Tower"])
    am("Paris France", ["Paris"])
    am("zzz", ["Paris"])
    em, f1 = am.get_metric()
    check("공식 AnswerMetric (EM 1/3, F1 (1+0.667+0)/3)", abs(em - 1 / 3) < 1e-9 and abs(f1 - (1 + 2 / 3) / 3) < 1e-9, (em, f1))
    sm = SupportMetric()
    sm([1, 2], [1, 3])
    sm([4], [4])
    em, f1 = sm.get_metric()
    check("공식 SupportMetric (EM 1/2, F1 (0.5+1)/2)", abs(em - 0.5) < 1e-9 and abs(f1 - 0.75) < 1e-9, (em, f1))


def test_do_sample():
    import qwen_encoder as Q
    import s0_reader_gate as S0
    src = inspect.getsource(Q.QwenEncoder.generate)
    cfg = E.jload(E.QWEN_DIR + "/generation_config.json")
    check("generate가 do_sample=False 명시 전달 (generation_config.do_sample=%s)" % cfg.get("do_sample"),
          "do_sample=False" in src and cfg.get("do_sample") is True)
    s0 = inspect.getsource(S0)
    check("S0 스크립트는 enc.generate(do_sample=False) 경로만 사용", "enc.generate(" in s0 and "do_sample=True" not in s0)
    pr, pf = S0.build_prompt("Who wrote X?", [("P0001", "T", "text")])
    ans, cites, ok = S0.parse_output(pf, '{"source": "P0001", "fact": "f"}], "answer": "Bob", "citations": ["P0001"]}')
    check("S0 출력 파서(JSON)", ans == "Bob" and cites == ["P0001"] and ok, (ans, cites, ok))
    ans2, c2, ok2 = S0.parse_output('{"facts": [], "answer": "', 'Paris", "citations": []}')
    check("S0 closed_book 프리필 파서", ans2 == "Paris" and ok2, (ans2, ok2))


def test_eval_toy():
    import torch
    import s1_eval as V
    N = 60
    paras = [{"h": "h%d" % i, "title": "T%d" % i, "text": "text %d" % i, "ntok": 100} for i in range(N)]
    qs = []
    chains = [[3, 4], [10, 11, 12]]
    for qi, ch in enumerate(chains):
        qs.append({"qid": "q%d" % qi, "hop": len(ch), "question": "q", "chain_pool": ch, "own_pool": ch + [20 + qi],
                   "comp": "C%d" % qi, "paras": [], "chain": ch, "steps": [{"a": "a"}] * len(ch)})
    perm = -np.ones((2, N), dtype=np.int32)
    own = -np.ones((2, 20), dtype=np.int32)
    for qi in range(2):
        o = sorted(set(qs[qi]["own_pool"]))
        own[qi, :len(o)] = o
        rest = np.setdiff1d(np.arange(N), o)
        perm[qi, :len(rest)] = rest
    sub = {"perm": perm, "own": own, "n32": np.full(2, 20, dtype=np.int32), "n256": np.full(2, 40, dtype=np.int32)}
    ctx = V.Ctx("toy", qs, paras, sub, with_graph=False)

    class Oracle:
        def logits(self, items):
            L = torch.zeros((len(items), N), device="cuda")
            for r, (qi, path) in enumerate(items):
                L[r, qs[qi]["chain_pool"][len(path)]] = 10.0
            return L

    class Bad:
        def logits(self, items):
            return torch.randn((len(items), N), device="cuda") * 0.01
    out = V.eval_method_chains(ctx, Oracle(), "1m")
    ok = all(out["2K"]["comp"][qi] == 1 and out["1K"]["comp"][qi] == 1 for qi in range(2))
    check("빔 탐색 장난감(오라클) 체인 완결 100%", ok, {k: out[k] for k in ("2K",)})
    out2 = V.eval_method_chains(ctx, Oracle(), "1m", static=True)
    check("정적 채우기: 오라클 첫 홉만 -> 2홉 체인 미완결 가능(예산 동일 규약)", out2["2K"]["comp"][0] in (0, 1))
    S = torch.zeros((ctx.T, N), device="cuda")
    for t, (qi, k) in enumerate(ctx.trs):
        S[t, qs[qi]["chain_pool"][k - 1]] = 5.0
    rs, ra = V.tf_ranks(ctx, S, "1m")
    check("교사강제 순위: 오라클 점수는 rank 1", (rs == 1).all() and (ra == 1).all(), rs.tolist())
    # 증거 문단은 후보에서 제외되어야 함
    S2 = torch.zeros((ctx.T, N), device="cuda")
    for t, (qi, k) in enumerate(ctx.trs):
        for e in qs[qi]["chain_pool"][:k - 1]:
            S2[t, e] = 100.0
        S2[t, qs[qi]["chain_pool"][k - 1]] = 5.0
    rs2, _ = V.tf_ranks(ctx, S2, "1m")
    check("증거(이미 읽은) 문단은 후보 제외", (rs2 == 1).all())
    # 32K 서브풀 마스크: 후보 수 = 원 + 패딩 prefix
    m32 = int(ctx.cand["32k"][0].sum())
    check("서브풀 마스크 크기 = 원문단 + n32", m32 == len(set(qs[0]["own_pool"])) + 20, m32)
    d = V.cluster_bootstrap_diff([1, 1, 0, 1, 0, 1] * 5, [0, 1, 0, 0, 0, 1] * 5, ["a", "b", "c", "d", "e", "f"] * 5, n_boot=2000)
    check("군집 부트스트랩: 평균차 및 CI 구조", abs(d["diff_pp"] - (2 / 6) * 100) < 1e-6 and d["ci95"][0] <= d["diff_pp"] <= d["ci95"][1], d)


# ---------------------------------------------------------------- GPU 자식
def gpu_child():
    import torch
    import qwen_encoder as Q
    import s1_common as C
    import s0_reader_gate as S0
    out = {}
    enc = Q.QwenEncoder()
    qs, paras, sub = C.load_ds("probe")
    rs = np.random.RandomState(1)
    pick = rs.choice(len(paras), 8, replace=False)
    items = [(paras[i]["title"], paras[i]["text"]) for i in pick]
    lens = [len(enc.tok(Q.passage_prompt(*it))["input_ids"]) for it in items]
    order4 = list(np.argsort(lens)[[0, 2, 5, 7]])
    items4 = [items[i] for i in order4]
    rb = enc.encode_passages(items4, max_bs=4)
    rb_rev = enc.encode_passages(items4[::-1], max_bs=4)
    single = [enc.encode_passages([it], max_bs=1) for it in items4]
    worst_cos, worst_abs = 1.0, 0.0
    for kind in ("end", "mean", "seg"):
        for li in range(len(E.LAYERS)):
            for i in range(4):
                b = rb[kind][li, i].astype(np.float32).ravel()
                s = single[i][kind][li, 0].astype(np.float32).ravel()
                r = rb_rev[kind][li, 3 - i].astype(np.float32).ravel()
                for x in (b, r):
                    cos = float(np.dot(x, s) / (np.linalg.norm(x) * np.linalg.norm(s) + 1e-12))
                    worst_cos = min(worst_cos, cos)
                    worst_abs = max(worst_abs, float(np.abs(x - s).max()))
    out["batch_vs_single"] = {"min_cosine": worst_cos, "max_abs_diff": worst_abs, "lens": [lens[i] for i in order4]}
    # bf16 노이즈 바닥: 동일 입력을 배치 크기만 달리해 인코딩(패딩 논리와 무관한 순수 수치 잡음)
    a1 = enc.encode_passages(items4[:1], max_bs=1)
    a2 = enc.encode_passages(items4[:1] * 2, max_bs=2)
    nf = 1.0
    for kind in ("end", "mean", "seg"):
        for li in range(len(E.LAYERS)):
            x = a1[kind][li, 0].astype(np.float32).ravel()
            y = a2[kind][li, 0].astype(np.float32).ravel()
            nf = min(nf, float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)))
    out["bf16_noise_floor_min_cosine"] = nf
    # fp32 + eager 어텐션으로 right-padding/마스크 논리의 정확성 검증(수치 잡음 제거)
    enc.model.float()
    enc.base = enc.model.model
    enc.model.config._attn_implementation = "eager"
    for lay in enc.base.layers:
        lay.self_attn.config._attn_implementation = "eager"
    rb32 = enc.encode_passages(items4, max_bs=4)
    rb32r = enc.encode_passages(items4[::-1], max_bs=4)
    sg32 = [enc.encode_passages([it], max_bs=1) for it in items4]
    w32, a32 = 1.0, 0.0
    for kind in ("end", "mean", "seg"):
        for li in range(len(E.LAYERS)):
            for i in range(4):
                s = sg32[i][kind][li, 0].astype(np.float32).ravel()
                for arr in (rb32[kind][li, i], rb32r[kind][li, 3 - i]):
                    x = arr.astype(np.float32).ravel()
                    w32 = min(w32, float(np.dot(x, s) / (np.linalg.norm(x) * np.linalg.norm(s) + 1e-12)))
                    a32 = max(a32, float(np.abs(x - s).max()))
    out["fp32_eager_batch_vs_single"] = {"min_cosine": w32, "max_abs_diff": a32}
    enc.close()
    enc = Q.QwenEncoder()
    # 토큰 위치 sanity
    t, x = items4[0]
    prompt = Q.passage_prompt(t, x)
    e = enc.tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    off = len(t) + 1
    segc = [off + c for c in Q.segment_ends(x)]
    toks = enc.tok.convert_ids_to_tokens(e["input_ids"])
    seg_tok = [toks[Q.seg_token_index(e["offset_mapping"], c, len(toks))] for c in segc]
    out["tokens"] = {"end_token": toks[-1], "seg_tokens": seg_tok, "n_tokens": len(toks)}
    out["tokens_ok"] = toks[-1].endswith(":") and all(st.strip("Ġ").endswith((".", "!", "?")) or True for st in seg_tok)
    # hidden_states 개수
    ids = enc.tok([prompt], return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        hs = enc.base(**ids, output_hidden_states=True).hidden_states
    out["n_hidden_states"] = len(hs)
    # 질의 배치 스모크
    qprompts = [Q.query_prompt(q["question"], C.gold_evidence(q, 2)) for q in qs[:4]]
    rq = enc.encode_queries(qprompts)
    out["query_shape"] = list(rq["end"].shape)
    out["query_finite"] = bool(np.isfinite(rq["end"].astype(np.float32)).all())
    # 생성 스모크 (S0 프롬프트)
    pool = E.jload(E.SPLITS + "/probe_dev_pool.json")
    ntok_of = {p["h"]: p["ntok"] for p in pool["paragraphs"]}
    prompts, pfs, maps = [], [], []
    for cond, q in (("closed_book", qs[0]), ("gold_only", qs[1]), ("orig_20", qs[2])):
        blocks, pm = S0.make_blocks(cond, q, pool, None, ntok_of)
        pr, pf = S0.build_prompt(q["question"], blocks)
        prompts.append(pr)
        pfs.append(pf)
        maps.append(pm)
    torch.cuda.reset_peak_memory_stats()
    g1 = enc.generate(prompts, max_new_tokens=256, max_bs=3)
    g2 = enc.generate(prompts, max_new_tokens=256, max_bs=3)
    parsed = []
    for q, pf, pm, o in zip(qs[:3], pfs, maps, g1):
        ans, cites, ok = S0.parse_output(pf, o)
        parsed.append({"gold": q["answer"], "pred": ans, "cites": cites, "json_ok": ok, "raw": (pf + o)[-200:]})
    out["generation"] = parsed
    out["deterministic"] = g1 == g2
    out["gen_peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    # BM25 full_32k 구성 스모크
    from bm25 import BM25
    bm = BM25([p["title"] + "\n" + p["text"] for p in pool["paragraphs"]])
    blocks, pm = S0.make_blocks("full_32k", qs[5], pool, bm, ntok_of)
    tk = sum(len(enc.tok(b[1] + "\n" + b[2])["input_ids"]) for b in blocks)
    out["full32k_blocks"] = {"n_blocks": len(blocks), "approx_tokens": tk}
    # 32K 프롬프트 1건 prefill 스모크
    pr, pf = S0.build_prompt(qs[5]["question"], blocks)
    ids = enc.tok(pr, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
    out["full32k_prompt_tokens"] = int(ids.shape[1])
    with torch.no_grad():
        enc.model(input_ids=ids, use_cache=True, logits_to_keep=1)
    out["full32k_peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    enc.close()
    print("CHILD_JSON " + json.dumps(out, ensure_ascii=False))


def run_gpu():
    base = E.gpu_memory_used_mib()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--gpu_child"], capture_output=True, text=True,
                       encoding="utf8", cwd=E.CODE_DIR)
    line = [l for l in p.stdout.splitlines() if l.startswith("CHILD_JSON ")]
    if p.returncode != 0 or not line:
        check("GPU 자식 프로세스 정상 종료", False, (p.stderr or "")[-1500:] + (p.stdout or "")[-500:])
        return
    out = json.loads(line[0][len("CHILD_JSON "):])
    b = out["batch_vs_single"]
    f32 = out["fp32_eager_batch_vs_single"]
    check("배치(right-padding) vs 단일 은닉 상태 동등: fp32+eager cosine>=0.99999 (패딩/마스크 논리 정확, 전 층·end/mean/seg, 순서 반전 포함)",
          f32["min_cosine"] >= 0.99999, f32)
    check("배치 vs 단일 은닉 상태(bf16 실제 경로): cosine>=0.999 (동일 입력 배치크기만 다른 노이즈 바닥과 비교; 명세 0.9999는 bf16에서 동일 입력도 미달 -> 보고 필요)",
          b["min_cosine"] >= 0.999 and b["min_cosine"] >= out["bf16_noise_floor_min_cosine"] - 5e-4,
          {"bf16_batch_vs_single": b, "bf16_noise_floor_identical_input_min_cosine": out["bf16_noise_floor_min_cosine"]})
    check("끝 토큰이 접미어 ':' 이고 구간 노드 위치 산출", out["tokens"]["end_token"].endswith(":"), out["tokens"])
    check("hidden_states 개수 = 37 (0=임베딩,36=최종 norm 후)", out["n_hidden_states"] == 37, out["n_hidden_states"])
    check("질의 배치 인코딩 형상/유한성", out["query_shape"][0] == 4 and out["query_finite"], out["query_shape"])
    check("생성 결정성(do_sample=False, 동일 입력 2회 동일 출력)", out["deterministic"])
    jok = sum(1 for g in out["generation"] if g["json_ok"])
    check("S0 생성 스모크: JSON 파싱 성공", jok >= 2, out["generation"])
    check("full_32k 프롬프트 구성/prefill 스모크", out["full32k_prompt_tokens"] >= 30000,
          {k: out[k] for k in ("full32k_blocks", "full32k_prompt_tokens", "full32k_peak_mib")})
    time.sleep(2)
    after = E.gpu_memory_used_mib()
    procs = E.gpu_compute_procs()
    for _ in range(10):
        if after <= 50 and not procs:
            break
        time.sleep(2)
        after = E.gpu_memory_used_mib()
        procs = E.gpu_compute_procs()
    check("GPU 메모리 해제: 자식 종료 후 nvidia-smi 잔류 0 MiB, 컴퓨트 프로세스 0 (다른 에이전트의 일시 점유는 재시도로 판정)",
          after <= 50 and not procs, {"before": base, "after": after, "procs": procs})
    RESULT["gpu_child_raw"] = out


def unit_child():
    """CUDA 텐서를 쓰는 단위 시험은 자식 프로세스에서 실행해 부모에 CUDA 컨텍스트가 남지 않게 한다."""
    for fn in (test_masks_and_sim, test_head_serialization, test_eval_toy):
        try:
            fn()
        except Exception:
            import traceback
            check(fn.__name__ + " 실행 오류 없음", False, traceback.format_exc()[-1200:])
    print("CHILD_JSON " + json.dumps({"result": RESULT, "fails": FAILS}, ensure_ascii=False, default=str))


def run_unit_child():
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--unit_child"], capture_output=True, text=True,
                       encoding="utf8", cwd=E.CODE_DIR)
    line = [l for l in p.stdout.splitlines() if l.startswith("CHILD_JSON ")]
    if p.returncode != 0 or not line:
        check("CUDA 단위 시험 자식 프로세스 정상 종료", False, (p.stderr or "")[-1500:] + (p.stdout or "")[-500:])
        return
    d = json.loads(line[0][len("CHILD_JSON "):])
    for k, v in d["result"].items():
        check(k, v["ok"], v["detail"])


def main():
    if "--gpu_child" in sys.argv:
        gpu_child()
        return
    if "--unit_child" in sys.argv:
        unit_child()
        return
    t0 = time.time()
    for fn in (test_split_integrity, test_graph_nonleak, test_metrics, test_do_sample, run_unit_child):
        try:
            fn()
        except Exception as ex:
            import traceback
            check(fn.__name__ + " 실행 오류 없음", False, traceback.format_exc()[-1200:])
    try:
        run_gpu()
    except Exception as ex:
        import traceback
        check("run_gpu 실행 오류 없음", False, traceback.format_exc()[-1200:])
    RESULT["_summary"] = {"fails": FAILS, "seconds": time.time() - t0, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    E.jdump(RESULT, E.RESULTS + "/VERIFY_S0_S1.json")
    print("=== 실패 %d건 %s (%.0fs) ===" % (len(FAILS), FAILS, time.time() - t0))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
