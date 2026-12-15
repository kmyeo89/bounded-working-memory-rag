"""S1 학습·탐침·평가 오케스트레이터 (SPRINT1_SPEC v1.1 §5).

--stage tune : train_pool 표본으로 헤드/MiniLM 학습, probe_dev에서만 층·풀링·표현·lr·τ·λ·그래프 모드 선택 후 잠금
               -> results/s1/tune/locked_config.json, TUNE_RESULT.json, heads/*.pt
--stage final: 잠금 설정으로 holdout_eval 에서 단 1회 평가 (final_done.json 이 있으면 --allow_rerun 없이는 거부)
--stage all  : tune -> final
스모크: 환경변수 S1_SMOKE=1 이면 부분 표본·smoke/ 경로 사용, final 은 probe 를 평가 대상으로 대체(holdout 열람 없음).
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

import env_setup as E
import s1_common as C
import s1_models as M
import s1_eval as V
from bm25 import BM25

DEV = "cuda"
OUT = E.RESULTS + "/s1"
HEADS = OUT + "/heads"
STEPS_DEFAULT, BS_DEFAULT = 1000, 64
LAMBDAS = (0.5, 1.0, 2.0, 4.0)


# ------------------------------ 학습 데이터 ------------------------------
def build_negatives(qs, corpus, trs, seed=E.SEED):
    """하드 네거티브: 자기 문항 비지지·neg_ok 문단(<=8) + 코퍼스 BM25 상위 16 (neg_ok 이고 체인 밖).
    neg_ok=False(PROTECTED 지지 해시·평가 풀 해시·패딩 예비)는 100% 제외한다."""
    rs = np.random.RandomState(seed)
    neg_ok = np.asarray([bool(p["neg_ok"]) for p in corpus])
    blocked = np.where(~neg_ok)[0]
    bm = BM25([p["title"] + "\n" + p["text"] for p in corpus])
    T = len(trs)
    pos = np.zeros(T, dtype=np.int64)
    chain = -np.ones((T, 4), dtype=np.int64)
    own_pad = -np.ones((T, 8), dtype=np.int64)
    own_cnt = np.zeros(T, dtype=np.int64)
    bm_pad = np.zeros((T, 16), dtype=np.int64)
    bm_cache = {}
    for t, (qi, k) in enumerate(trs):
        q = qs[qi]
        cp = q["chain_pool"]
        pos[t] = cp[k - 1]
        chain[t, :len(cp)] = cp
        own = [i for i, p in zip(q["own_pool"], q["paras"]) if (not p["sup"]) and neg_ok[i]]
        rs.shuffle(own)
        own = own[:8]
        own_pad[t, :len(own)] = own
        own_cnt[t] = len(own)
        if qi not in bm_cache:
            s = bm.score(q["question"])
            s[blocked] = -1e9
            s[np.asarray(cp)] = -1e9
            idx = np.argpartition(-s, 16)[:16]
            bm_cache[qi] = idx[np.argsort(-s[idx])]
        bm_pad[t] = bm_cache[qi]
    used = set(own_pad[own_pad >= 0].tolist()) | set(bm_pad.ravel().tolist())
    exposure = int(sum(1 for i in used if not neg_ok[i]))
    return {"pos": pos, "chain": chain, "own_pad": own_pad, "own_cnt": own_cnt, "bm_pad": bm_pad,
            "used_negative_paragraphs": len(used), "non_neg_ok_exposure": exposure}


def gpu_t(a, dtype=None):
    t = torch.as_tensor(np.asarray(a), device=DEV)
    return t.to(dtype) if dtype else t


def load_K(ds, layer, rep, pooling):
    if rep == "single":
        return torch.from_numpy(np.asarray(C.load_para_feat(ds, layer, pooling, mmap=False))).to(DEV)
    seg = np.asarray(C.load_para_feat(ds, layer, "seg", mmap=False))
    end = np.asarray(C.load_para_feat(ds, layer, "end", mmap=False))
    return torch.from_numpy(np.concatenate([seg, end[:, None]], 1)).to(DEV)


def load_Q(ds, qkind, layer, pooling):
    return torch.from_numpy(np.asarray(C.load_q_feat(ds, qkind, layer, pooling, mmap=False))).to(DEV)


class TrainData:
    def __init__(self):
        self.qs, self.corpus, _ = C.load_ds("train")
        self.trs = C.transitions(self.qs)
        t0 = time.time()
        self.neg = build_negatives(self.qs, self.corpus, self.trs)
        E.log("학습 전이 %d, 네거티브 구성 %.0fs, 사용 네거티브 문단 %d, 비허용(보호/평가풀/예비) 노출 %d" % (
            len(self.trs), time.time() - t0, self.neg["used_negative_paragraphs"], self.neg["non_neg_ok_exposure"]), "s1")
        assert self.neg["non_neg_ok_exposure"] == 0
        self.pos = gpu_t(self.neg["pos"])
        self.chain = gpu_t(self.neg["chain"])
        self.own_pad = gpu_t(self.neg["own_pad"])
        self.own_cnt = gpu_t(self.neg["own_cnt"])
        self.bm_pad = gpu_t(self.neg["bm_pad"])


def head_name(method, rep):
    return "%s_%s" % (method, rep)


def save_head(head, name, cfg):
    os.makedirs(HEADS, exist_ok=True)
    torch.save({"sd": head.state_dict(), "cfg": cfg}, HEADS + "/%s.pt" % name)


def load_head(name):
    ck = torch.load(HEADS + "/%s.pt" % name, map_location=DEV)
    # 버퍼는 서로 독립된 텐서여야 한다(공유 시 load_state_dict 가 mu_q 를 mu_k 로 덮어쓰는 앨리어싱 결함이 있었음)
    h = M.Head(torch.zeros(2560, device=DEV), torch.ones(2560, device=DEV),
               torch.zeros(2560, device=DEV), torch.ones(2560, device=DEV)).to(DEV)
    h.load_state_dict(ck["sd"])
    h.eval()
    return h, ck["cfg"]


# ------------------------------ 교사강제 점수 ------------------------------
def tf_scores_head(ctx, head, cfg, qkind):
    """cfg: layer,pooling,rep,tau. 반환 [T,N] 로짓(=코사인/τ), 키 임베딩."""
    K = load_K(ctx.ds, cfg["layer"], cfg["rep"], cfg["pooling"])
    Kemb = M.embed_keys(head, K)
    del K
    Qf = load_Q(ctx.ds, qkind, cfg["layer"], cfg["pooling"])
    qe = M.embed_queries(head, Qf)
    S = M.sim(qe, Kemb) / cfg["tau"]
    return S, Kemb, Qf


def tf_scores_bm25(ctx, mode):
    rows = []
    cache = {}
    for qi, k in ctx.trs:
        q = ctx.qs[qi]
        text = q["question"]
        if mode == "gold":
            text += " " + " ".join(C.gold_answers(q, k))
        elif mode == "prac":
            text += " " + " ".join(ctx.ex[q["qid"]][str(j)] for j in range(1, k))
        if text not in cache:
            cache[text] = ctx.bm25.score(text)
        rows.append(cache[text])
    return torch.as_tensor(np.stack(rows), device=DEV) / 2.0


def minilm_items(ctx):
    return [(ctx.qs[qi]["question"], list(reversed(C.gold_evidence(ctx.qs[qi], k)))) for qi, k in ctx.trs]


def mean_r5(ctx, S):
    rs, ra = V.tf_ranks(ctx, S, "1m")
    return float((rs <= 5).mean()) * 100


# ------------------------------ 튜닝 ------------------------------
def tune_head(td, probe, method, rep, steps, bs, log_rows):
    """method in rbs|tb. 1차: 층×풀링(고정 lr=1e-3,τ=0.05) → 2차: 최적 층·풀링에서 lr×τ 4칸."""
    qkind_train = "rbs" if method == "rbs" else "tbg"
    qkind_eval = "rbs" if method == "rbs" else "tbp"
    results = []
    best = None

    def run(layer, pooling, lr, tau):
        nonlocal best
        Ktr = load_K("train", layer, rep, pooling)
        Qtr = load_Q("train", qkind_train, layer, pooling)
        cfg = {"lr": lr, "tau": tau, "steps": steps, "bs": bs}
        head, secs, loss = M.train_head(Qtr, Ktr, td.pos, td.chain, td.own_pad, td.own_cnt, td.bm_pad, cfg)
        del Ktr, Qtr
        hcfg = {"layer": layer, "pooling": pooling, "rep": rep, "tau": tau, "lr": lr, "method": method}
        S, Kemb, Qf = tf_scores_head(probe, head, hcfg, qkind_eval)
        r5 = mean_r5(probe, S)
        row = dict(hcfg, probe_R5=r5, train_seconds=secs, final_loss=loss)
        results.append(row)
        log_rows.append(dict(row, name=head_name(method, rep)))
        E.log("튜닝 %s_%s L%d %s lr=%g tau=%g -> probe R@5 %.2f (%.0fs)" % (
            method, rep, layer, pooling, lr, tau, r5, secs), "s1")
        if best is None or r5 > best[0]:
            best = (r5, head, hcfg)
        del S, Kemb, Qf
        torch.cuda.empty_cache()

    poolings = ("end", "mean") if rep == "single" else ("end",)
    for layer, pooling in itertools.product(E.LAYERS, poolings):
        run(layer, pooling, 1e-3, 0.05)
    b = best[2]
    for lr, tau in itertools.product((3e-4, 1e-3), (0.03, 0.07)):
        if lr == 1e-3 and tau == 0.05:
            continue
        run(b["layer"], b["pooling"], lr, tau)
    save_head(best[1], head_name(method, rep), best[2])
    return best[2], results


def tune_minilm(td, probe, steps, bs, log_rows):
    best = None
    tq = [(td.qs[qi]["question"], list(reversed(C.gold_evidence(td.qs[qi], k)))) for qi, k in td.trs]
    items = minilm_items(probe)
    for lr, tau in itertools.product((2e-5, 5e-5, 1e-4, 2e-4), (0.02, 0.05)):
        ml = M.MiniLM()
        cfg = {"lr": lr, "tau": tau, "steps": steps, "bs": bs}
        secs, loss = M.train_minilm(ml, tq, td.corpus, td.trs, td.qs, td.neg, cfg)
        D = ml.doc_matrix(probe.paras)
        ml.trunc = {"queries": 0, "truncated": 0}
        Qm = torch.cat([ml.enc_queries(items[i:i + 128], count=True) for i in range(0, len(items), 128)])
        S = (Qm @ D.T) / tau
        r5 = mean_r5(probe, S)
        row = {"method": "minilm_mdr", "lr": lr, "tau": tau, "probe_R5": r5, "train_seconds": secs,
               "final_loss": loss, "probe_query_truncation": dict(ml.trunc)}
        log_rows.append(row)
        E.log("MiniLM-MDR lr=%g tau=%g -> probe R@5 %.2f (%.0fs) 잘림 %s" % (lr, tau, r5, secs, ml.trunc), "s1")
        if best is None or r5 > best[0]:
            best = (r5, {k: v.detach().cpu() for k, v in ml.model.state_dict().items()}, row)
        del ml, D, Qm, S
        torch.cuda.empty_cache()
    os.makedirs(HEADS, exist_ok=True)
    torch.save({"sd": best[1], "cfg": best[2]}, HEADS + "/minilm_best.pt")
    return best[2]


def load_minilm():
    ml = M.MiniLM()
    ck = torch.load(HEADS + "/minilm_best.pt", map_location="cpu")
    ml.model.load_state_dict(ck["sd"])
    ml.model.to(DEV).eval()
    return ml, ck["cfg"]


# ------------------------------ 방법 구성 ------------------------------
class Methods:
    """평가 대상 방법 모음: 교사강제 점수와 빔 스코어러를 만든다."""

    def __init__(self, ctx, cache, lock, ml=None):
        self.ctx, self.cache, self.lock = ctx, cache, lock
        self.heads = {}
        self.ml = ml
        self.ml_cfg = lock.get("minilm")
        self.Demb = self.ml.doc_matrix(ctx.paras) if ml is not None else None

    def head(self, method, rep):
        name = head_name(method, rep)
        if name not in self.heads:
            h, cfg = load_head(name)
            K = load_K(self.ctx.ds, cfg["layer"], cfg["rep"], cfg["pooling"])
            Kemb = M.embed_keys(h, K)
            del K
            self.heads[name] = (h, cfg, Kemb, {})
        return self.heads[name]

    def tf_S(self, name):
        """name: rbs_single | rbs_multi | tbg_single | tbg_multi | tbp_single | tbp_multi | minilm | bm25_static|gold|prac"""
        ctx = self.ctx
        if name.startswith("bm25_"):
            return tf_scores_bm25(ctx, name.split("_")[1])
        if name == "minilm":
            Qm = self.ml.query_matrix(minilm_items(ctx), count=True)
            return (Qm @ self.Demb.T) / self.ml_cfg["tau"]
        kind, rep = name.split("_")
        h, cfg, Kemb, qf = self.head("rbs" if kind == "rbs" else "tb", rep)
        if kind not in qf:
            qf[kind] = load_Q(ctx.ds, kind, cfg["layer"], cfg["pooling"])
        qe = M.embed_queries(h, qf[kind])
        return M.sim(qe, Kemb) / cfg["tau"]

    def tf_q0_S(self, name):
        """q0(질문 단독 첫 홉 상태)로 이후 홉 목표를 찾는 대조: 각 전이 행을 (qi,k=1) 질의로 대체."""
        ctx = self.ctx
        kind, rep = name.split("_")
        h, cfg, Kemb, qf = self.head("rbs" if kind == "rbs" else "tb", rep)
        if kind not in qf:
            qf[kind] = load_Q(ctx.ds, kind, cfg["layer"], cfg["pooling"])
        idx = torch.tensor([ctx.tf_index[(qi, 1)] for qi, _ in ctx.trs], device=DEV)
        qe = M.embed_queries(h, qf[kind][idx])
        return M.sim(qe, Kemb) / cfg["tau"]

    def scorer(self, name):
        ctx = self.ctx
        if name.startswith("bm25_"):
            return V.BM25Scorer(name.split("_")[1], ctx, self.cache)
        if name == "minilm":
            return V.MiniScorer(self.ml, self.Demb, self.ml_cfg["tau"], ctx)
        kind, rep = name.split("_")
        h, cfg, Kemb, qf = self.head("rbs" if kind == "rbs" else "tb", rep)
        qkind0 = "rbs" if kind == "rbs" else ("tbg" if kind == "tbg" else "tbp")
        if qkind0 not in qf:
            qf[qkind0] = load_Q(ctx.ds, qkind0, cfg["layer"], cfg["pooling"])
        return V.DenseScorer({"rbs": "rbs", "tbg": "tbg", "tbp": "tbp"}[kind], h, Kemb, cfg["tau"], cfg["layer"],
                             cfg["pooling"], ctx, self.cache, qf[qkind0].cpu().numpy())


def chain_cell(outs, ctx, bn="2K", hops=(3, 4)):
    return V.rate({qi: v for qi, v in outs[bn]["comp"].items()}, list(outs[bn]["comp"]), hops, ctx)


# ------------------------------ tune 단계 ------------------------------
def stage_tune(args):
    os.makedirs(OUT + "/tune", exist_ok=True)
    t_all = time.time()
    qs, paras, sub = C.load_ds("probe")
    probe = V.Ctx("probe", qs, paras, sub)
    probe.ex = E.jload(C.extract_path("probe"))
    log_rows = []
    lock = {"hidden_state_convention": E.HIDDEN_STATE_CONVENTION, "steps": args.steps, "bs": args.bs}
    td = None
    if args.reuse_heads_from:
        # 결함(load_head 앨리어싱) 정정 후 클린 재평가: 저장된 .pt 체크포인트는 정상이므로 재학습 없이 재사용한다.
        import shutil
        src = args.reuse_heads_from
        os.makedirs(HEADS, exist_ok=True)
        for fn in os.listdir(src):
            if fn.endswith(".pt"):
                shutil.copy2(src + "/" + fn, HEADS + "/" + fn)
        for method in ("rbs", "tb"):
            for rep in ("single", "multi"):
                lock[head_name(method, rep)] = torch.load(HEADS + "/%s.pt" % head_name(method, rep), map_location="cpu")["cfg"]
        lock["minilm"] = torch.load(HEADS + "/minilm_best.pt", map_location="cpu")["cfg"]
        lock["heads_reused_from"] = src
        prior = os.path.join(os.path.dirname(src.rstrip("/\\")), "tune", "TUNE_RESULT.json")
        if os.path.exists(prior):
            log_rows = E.jload(prior)["grid_rows"]
        E.log("헤드 재사용: %s (재학습 없음)" % src, "s1")
    else:
        td = TrainData()
        for method in ("rbs", "tb"):
            for rep in ("single", "multi"):
                cfg, _ = tune_head(td, probe, method, rep, args.steps, args.bs, log_rows)
                lock[head_name(method, rep)] = cfg
        lock["minilm"] = tune_minilm(td, probe, args.steps, args.bs, log_rows)
    del td
    torch.cuda.empty_cache()
    # 프로브 교사강제 + 빔 (4B 온라인)
    from qwen_encoder import QwenEncoder
    enc = QwenEncoder()
    cache = V.StateCache(enc)
    ml, _ = load_minilm()
    mt = Methods(probe, cache, lock, ml)
    tf = {}
    for name in ("bm25_static", "bm25_gold", "bm25_prac", "minilm", "rbs_single", "rbs_multi", "tbg_single",
                 "tbg_multi", "tbp_single", "tbp_multi"):
        S = mt.tf_S(name)
        tf[name] = {}
        for sc in V.SCALES:
            rs, ra = V.tf_ranks(probe, S, sc)
            tf[name][sc] = V.tf_table(probe, rs, ra)
    cov = probe.edge_coverage()
    E.log("probe 그래프 간선 커버리지: %s" % cov, "s1")
    # 그래프 모드 교사강제 (RbS)
    tf_graph = {}
    for name in ("rbs_single", "rbs_multi"):
        S = mt.tf_S(name)
        for gm, lam in [("none", 0)] + [("soft", l) for l in LAMBDAS] + [("hard", 0)]:
            rs, ra = V.tf_ranks(probe, S, "1m", gm, lam)
            tf_graph["%s|%s|%g" % (name, gm, lam)] = r_summary(rs)
    # 빔: RbS 후보 (그래프 모드 × 표현), 1M·2K·3+4홉 주 셀
    beam = {}
    sel = {}
    for rep in ("single", "multi"):
        name = "rbs_" + rep
        sc = mt.scorer(name)
        variants = [("none", 0.0)] + [("soft", l) for l in LAMBDAS] + [("hard", 0.0)]
        rates = {}
        for gm, lam in variants:
            outs = V.eval_method_chains(probe, sc, "1m", gm, lam)
            r = chain_cell(outs, probe)
            rates[(gm, lam)] = r
            beam["%s|%s|%g" % (name, gm, lam)] = {"cell_1M_2K_3+4": r, "cell_1M_1K_3+4": chain_cell(outs, probe, "1K"),
                                                 "seconds": outs["seconds"]}
            E.log("probe 빔 %s %s λ=%g: 1M·2K·3+4홉 체인완결 %.2f%%" % (name, gm, lam, r), "s1")
        base = rates[("none", 0.0)]
        soft_best = max(((k, v) for k, v in rates.items() if k[0] == "soft"), key=lambda kv: kv[1])
        hard = rates[("hard", 0.0)]
        choice = ("none", 0.0)
        best_v = base
        for k, v in [soft_best, (("hard", 0.0), hard)]:
            if v >= best_v + 1.0:
                choice, best_v = k, v
        sel[rep] = {"graph": choice[0], "lam": choice[1], "rate": best_v, "none_rate": base}
    main_rep = "single"
    if sel["multi"]["rate"] >= sel["single"]["rate"] + 1.0:
        main_rep = "multi"
    lock["main"] = {"rep": main_rep, "graph": sel[main_rep]["graph"], "lam": sel[main_rep]["lam"]}
    lock["graph_by_rep"] = sel
    lock["edge_coverage_probe"] = cov
    # TB 대조군: 실용 추출 기준으로 표현 선택 (가장 강한 대조)
    tb_rates = {}
    for rep in ("single", "multi"):
        outs = V.eval_method_chains(probe, mt.scorer("tbp_" + rep), "1m")
        tb_rates[rep] = chain_cell(outs, probe)
        beam["tbp_%s|none|0" % rep] = {"cell_1M_2K_3+4": tb_rates[rep], "seconds": outs["seconds"]}
        E.log("probe 빔 tbp_%s: %.2f%%" % (rep, tb_rates[rep]), "s1")
    lock["tb_control_rep"] = max(tb_rates, key=tb_rates.get)
    lock["tune_seed"] = E.SEED
    E.jdump(lock, OUT + "/tune/locked_config.json")
    E.jdump({"grid_rows": log_rows, "probe_tf": tf, "probe_tf_graph": tf_graph, "probe_beam": beam,
             "lock": lock, "cache_stats": cache.stats, "seconds": time.time() - t_all}, OUT + "/tune/TUNE_RESULT.json")
    E.log("튜닝 완료. 잠금: %s" % json.dumps(lock, ensure_ascii=False), "s1")
    enc.close()
    return lock


def r_summary(rs):
    return {"R@5": float((rs <= 5).mean()) * 100, "R@10": float((rs <= 10).mean()) * 100}


# ------------------------------ final 단계 ------------------------------
def stage_final(args):
    lock = E.jload(OUT + "/tune/locked_config.json")
    ds = "probe" if E.SMOKE else "hold"
    done = OUT + "/final/final_done.json"
    if os.path.exists(done) and not args.allow_rerun:
        raise SystemExit("holdout_eval 최종 평가는 1회만 허용된다 (final_done.json 존재). 재실행은 --allow_rerun")
    os.makedirs(OUT + "/final", exist_ok=True)
    t_all = time.time()
    qs, paras, sub = C.load_ds(ds)
    ctx = V.Ctx(ds, qs, paras, sub)
    if ds in ("probe", "hold"):
        ctx.ex = E.jload(C.extract_path(ds))
    from qwen_encoder import QwenEncoder
    enc = QwenEncoder()
    cache = V.StateCache(enc)
    ml, _ = load_minilm()
    mt = Methods(ctx, cache, lock, ml)
    main = lock["main"]
    main_name = "rbs_" + main["rep"]
    res = {"locked": lock, "ds": ds, "n_questions": len(qs), "by_hop": {str(h): sum(1 for q in qs if q["hop"] == h) for h in (2, 3, 4)},
           "tf": {}, "tf_graph": {}, "chains": {}, "per_question": {}, "storage": {
               "single_raw_bytes_per_paragraph": 2560 * 2, "multi_raw_bytes_per_paragraph": 4 * 2560 * 2,
               "head_single_bytes_per_paragraph(512-d fp16)": 512 * 2, "head_multi_bytes_per_paragraph": 4 * 512 * 2}}
    names = ["bm25_static", "bm25_gold", "bm25_prac", "minilm", "tbg_single", "tbg_multi", "tbp_single", "tbp_multi",
             "rbs_single", "rbs_multi"]
    for name in names:
        S = mt.tf_S(name)
        res["tf"][name] = {}
        for sc in V.SCALES:
            rs, ra = V.tf_ranks(ctx, S, sc)
            res["tf"][name][sc] = V.tf_table(ctx, rs, ra)
    # q0 대비 q1 -> hop2 R@5 (주 RbS, 1M)
    S_true = mt.tf_S(main_name)
    S_q0 = mt.tf_q0_S(main_name)
    rs_t, _ = V.tf_ranks(ctx, S_true, "1m")
    rs_0, _ = V.tf_ranks(ctx, S_q0, "1m")
    ks = np.asarray([k for _, k in ctx.trs])
    m2 = ks == 2
    res["q1_vs_q0_hop2"] = {"R@5_q1_state": float((rs_t[m2] <= 5).mean()) * 100,
                            "R@5_q0_state": float((rs_0[m2] <= 5).mean()) * 100,
                            "delta_pp": float((rs_t[m2] <= 5).mean() - (rs_0[m2] <= 5).mean()) * 100,
                            "criterion_ge_15pp": bool((rs_t[m2] <= 5).mean() - (rs_0[m2] <= 5).mean() >= 0.15), "n": int(m2.sum())}
    for rep in ("single", "multi"):
        S = mt.tf_S("rbs_" + rep)
        for gm, lam in [("none", 0.0), ("soft", lock["graph_by_rep"][rep]["lam"] or 1.0), ("hard", 0.0)]:
            rs, ra = V.tf_ranks(ctx, S, "1m", gm, lam)
            res["tf_graph"]["rbs_%s|%s|%g" % (rep, gm, lam)] = V.tf_table(ctx, rs, ra)
    res["edge_coverage"] = ctx.edge_coverage()
    # 빔 체인 완결
    runs = [("bm25_static", "none", 0.0, True), ("rbs_single_static", "none", 0.0, True),
            ("bm25_gold", "none", 0.0, False), ("bm25_prac", "none", 0.0, False), ("minilm", "none", 0.0, False),
            ("tbg_single", "none", 0.0, False), ("tbp_single", "none", 0.0, False),
            ("tbg_multi", "none", 0.0, False), ("tbp_multi", "none", 0.0, False)]
    for rep in ("single", "multi"):
        lam = lock["graph_by_rep"][rep]["lam"] or 1.0
        runs += [("rbs_" + rep, "none", 0.0, False), ("rbs_" + rep, "soft", lam, False),
                 ("rbs_" + rep, "hard", 0.0, False)]
    qsel = list(range(ctx.nq))
    for name, gm, lam, static in runs:
        for sc in V.SCALES:
            if name == "rbs_single_static":
                scorer = mt.scorer("rbs_single")
            else:
                scorer = mt.scorer(name)
            outs = V.eval_method_chains(ctx, scorer, sc, gm, lam, static=static)
            key = "%s|%s|%g|%s" % (name, gm, lam, sc)
            tab = {}
            for bn in ("1K", "2K"):
                comp = outs[bn]["comp"]
                tab[bn] = {"all": V.rate(comp, qsel), "2hop": V.rate(comp, qsel, (2,), ctx),
                           "3hop": V.rate(comp, qsel, (3,), ctx), "4hop": V.rate(comp, qsel, (4,), ctx),
                           "3+4hop": V.rate(comp, qsel, (3, 4), ctx),
                           "support_recall_3+4": float(np.mean([outs[bn]["rec"][qi] for qi in qsel if ctx.qs[qi]["hop"] >= 3])) * 100}
            tab["seconds"] = outs["seconds"]
            tab["sec_per_question"] = outs["seconds"] / max(1, len(qsel))
            if "top1" in outs:
                tab["top1_complete_3+4"] = V.rate(outs["top1"], qsel, (3, 4), ctx)
            res["chains"][key] = tab
            res["per_question"][key] = {"1K": {str(ctx.qs[qi]["qid"]): outs["1K"]["comp"][qi] for qi in qsel},
                                        "2K": {str(ctx.qs[qi]["qid"]): outs["2K"]["comp"][qi] for qi in qsel}}
            E.log("final %s: 2K·3+4 %.2f%% (%.0fs)" % (key, tab["2K"]["3+4hop"], outs["seconds"]), "s1")
    # 주 비교: 1M·2K·3+4홉, 군집 부트스트랩
    q34 = [qi for qi in qsel if ctx.qs[qi]["hop"] >= 3]
    comps = [ctx.qs[qi]["comp"] for qi in q34]
    mkey = "%s|%s|%g|1m" % (main_name, main["graph"], main["lam"] if main["graph"] == "soft" else 0.0)
    tb_rep = lock["tb_control_rep"]
    controls = {"MiniLM_MDR": "minilm|none|0|1m", "TB_prac": "tbp_%s|none|0|1m" % tb_rep,
                "TB_gold": "tbg_%s|none|0|1m" % tb_rep, "BM25_bridge_prac": "bm25_prac|none|0|1m",
                "BM25_bridge_gold": "bm25_gold|none|0|1m", "BM25_static": "bm25_static|none|0|1m"}
    pq = res["per_question"]
    a = np.asarray([pq[mkey]["2K"][ctx.qs[qi]["qid"]] for qi in q34])
    res["main_key"] = mkey
    res["main_rate_ci"] = V.cluster_bootstrap_rate(a, comps)
    res["primary_comparison"] = {}
    for cn, ck in controls.items():
        b = np.asarray([pq[ck]["2K"][ctx.qs[qi]["qid"]] for qi in q34])
        d = V.cluster_bootstrap_diff(a, b, comps)
        d["control_key"] = ck
        d["control_rate"] = float(b.mean() * 100)
        d["criterion_ge_3pp_and_ci_lower_gt_0"] = bool(d["diff_pp"] >= 3.0 and d["ci_lower_gt_0"])
        res["primary_comparison"][cn] = d
    res["hypothesis_flags"] = {
        "q1_vs_q0_ge_15pp": res["q1_vs_q0_hop2"]["criterion_ge_15pp"],
        "beats_MiniLM_MDR": res["primary_comparison"]["MiniLM_MDR"]["criterion_ge_3pp_and_ci_lower_gt_0"],
        "beats_TB_prac": res["primary_comparison"]["TB_prac"]["criterion_ge_3pp_and_ci_lower_gt_0"],
        "ge_BM25_bridge_prac(point)": res["primary_comparison"]["BM25_bridge_prac"]["diff_pp"] >= 0.0,
        "note": "판정(지지/미확정/기각)은 코디네이터·연구 동료 몫. 여기서는 사전 등록 기준 충족 여부만 기록한다."}
    res["cache_stats"] = cache.stats
    res["minilm_query_truncation_final"] = dict(ml.trunc)
    res["seconds"] = time.time() - t_all
    E.jdump(res, OUT + "/final/S1_RESULT.json")
    E.jdump({"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "ds": ds}, done)
    E.log("final 완료 %.0fs" % res["seconds"], "s1")
    enc.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--bs", type=int, default=BS_DEFAULT)
    ap.add_argument("--allow_rerun", action="store_true")
    ap.add_argument("--reuse_heads_from", default="", help="tune 재학습 없이 기존 heads 디렉터리(.pt)를 재사용 (결함 정정 클린 재평가용)")
    args = ap.parse_args()
    if E.SMOKE:
        args.steps = min(args.steps, 30)
    if args.stage in ("tune", "all"):
        stage_tune(args)
    if args.stage in ("final", "all"):
        stage_final(args)
    print("OK; GPU 프로세스:", E.gpu_compute_procs())


if __name__ == "__main__":
    main()
