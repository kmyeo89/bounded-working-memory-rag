"""S1 평가: 교사강제 R@K, 자율 빔 탐색(B=4) 체인 완결 재현율, 작업기억 채우기, 군집 부트스트랩."""
import hashlib
import time

import numpy as np
import torch

import env_setup as E
import s1_common as C
from bm25 import BM25

DEV = "cuda"
SCALES = ("32k", "256k", "1m")
BUDGETS = {"1K": 1024, "2K": 2048}


class Ctx:
    """평가 데이터셋(probe/hold) 컨텍스트."""

    def __init__(self, ds, qs, paras, sub, with_graph=True):
        self.ds, self.qs, self.paras, self.sub = ds, qs, paras, sub
        self.N = len(paras)
        self.nq = len(qs)
        self.ntok = np.asarray([p["ntok"] for p in paras], dtype=np.int64)
        self.trs = C.transitions(qs)
        self.T = len(self.trs)
        self.tf_index = {t: i for i, t in enumerate(self.trs)}
        self.qi_t = torch.tensor([qi for qi, _ in self.trs], device=DEV)
        self.k_t = torch.tensor([k for _, k in self.trs], device=DEV)
        self.pos_t = torch.tensor([qs[qi]["chain_pool"][k - 1] for qi, k in self.trs], device=DEV)
        self.hop_t = np.asarray([qs[qi]["hop"] for qi, _ in self.trs])
        self.cand = {}
        for sc in SCALES:
            m = torch.zeros((self.nq, self.N), dtype=torch.bool, device=DEV)
            if sc == "1m":
                m[:] = True
            else:
                n = sub["n32"] if sc == "32k" else sub["n256"]
                for qi in range(self.nq):
                    own = sub["own"][qi]
                    own = own[own >= 0]
                    m[qi, torch.as_tensor(own, dtype=torch.long, device=DEV)] = True
                    pr = sub["perm"][qi, :int(n[qi])]
                    m[qi, torch.as_tensor(pr, dtype=torch.long, device=DEV)] = True
            self.cand[sc] = m
        self.indptr = self.indices = None
        if with_graph and (C.graph_path(ds) and __import__("os").path.exists(C.graph_path(ds))):
            g = np.load(C.graph_path(ds))
            self.indptr, self.indices = g["indptr"], g["indices"]
        self._bm25 = None
        self._nbr_tf = None
        self.ex = None

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25([p["title"] + "\n" + p["text"] for p in self.paras])
        return self._bm25

    def nbr_row(self, path):
        out = np.zeros(self.N, dtype=bool)
        if self.indptr is None:
            return out
        for a in path:
            out[self.indices[self.indptr[a]:self.indptr[a + 1]]] = True
        out[list(path)] = False
        return out

    def nbr_tf(self):
        if self._nbr_tf is None:
            m = np.zeros((self.T, self.N), dtype=bool)
            for t, (qi, k) in enumerate(self.trs):
                ev = self.qs[qi]["chain_pool"][:k - 1]
                if ev:
                    m[t] = self.nbr_row(ev)
            self._nbr_tf = torch.as_tensor(m, device=DEV)
        return self._nbr_tf

    def edge_coverage(self):
        """정답 전이(hop k-1 -> hop k, k>=2)가 그래프 간선으로 연결되는 비율 (무방향)."""
        if self.indptr is None:
            return None
        hit = tot = 0
        by = {}
        for qi, q in enumerate(self.qs):
            cp = q["chain_pool"]
            for k in range(2, q["hop"] + 1):
                a, b = cp[k - 2], cp[k - 1]
                nb = self.indices[self.indptr[a]:self.indptr[a + 1]]
                ok = bool((nb == b).any())
                hit += ok
                tot += 1
                d = by.setdefault(q["hop"], [0, 0])
                d[0] += ok
                d[1] += 1
        return {"all": hit / max(1, tot), "n": tot, "by_hop": {str(h): v[0] / v[1] for h, v in by.items()}}


# ------------------------------ 교사강제 R@K ------------------------------
def _tf_aux(ctx):
    if getattr(ctx, "_aux", None) is None:
        ev = torch.zeros((ctx.T, ctx.N), dtype=torch.bool, device=DEV)
        rem = torch.zeros((ctx.T, 3), dtype=torch.long, device=DEV)
        remv = torch.zeros((ctx.T, 3), dtype=torch.bool, device=DEV)
        for t, (qi, k) in enumerate(ctx.trs):
            cp = ctx.qs[qi]["chain_pool"]
            if k > 1:
                ev[t, torch.as_tensor(cp[:k - 1], dtype=torch.long, device=DEV)] = True
            for j in range(1, 4):
                if k - 1 + j < len(cp):
                    rem[t, j - 1] = cp[k - 1 + j]
                    remv[t, j - 1] = True
        ctx._aux = (ev, rem, remv)
    return ctx._aux


@torch.no_grad()
def tf_ranks(ctx, S, scale, graph="none", lam=0.0):
    """S: [T,N] 점수/로짓 (GPU). 반환 (rank_strict[T], rank_any[T]) numpy; 후보 밖/마스크는 N+1."""
    ev, rem, remv = _tf_aux(ctx)
    S = S.clone().float()
    cm = ctx.cand[scale][ctx.qi_t] & ~ev
    if graph != "none":
        nb = ctx.nbr_tf()
        has = (ctx.k_t >= 2).unsqueeze(1)
        if graph == "soft":
            S = S + lam * nb.float()
        elif graph == "hard":
            cm = cm & (nb | ~has)
    S = S.masked_fill(~cm, -1e9)
    ar = torch.arange(ctx.T, device=DEV)

    def rank_of(idx):
        tgt = S[ar, idx]
        r = (S > tgt.unsqueeze(1)).sum(1) + 1
        return torch.where(tgt <= -1e8, torch.full_like(r, ctx.N + 1), r)
    rs = rank_of(ctx.pos_t)
    ra = rs.clone()
    for j in range(3):
        r = rank_of(rem[:, j])
        ra = torch.where(remv[:, j], torch.minimum(ra, r), ra)
    return rs.cpu().numpy(), ra.cpu().numpy()

def r_at(ranks, ks=(2, 5, 10)):
    return {"R@%d" % k: float((ranks <= k).mean()) * 100 for k in ks}


def tf_table(ctx, rs, ra):
    """홉 위치 k(1..4)별 + 전체 R@2/5/10 (strict, any)."""
    out = {"all": {"strict": r_at(rs), "any": r_at(ra), "n": int(len(rs))}}
    ks = np.asarray([k for _, k in ctx.trs])
    for k in (1, 2, 3, 4):
        m = ks == k
        if m.sum():
            out["k%d" % k] = {"strict": r_at(rs[m]), "any": r_at(ra[m]), "n": int(m.sum())}
    return out


# ------------------------------ 자율 빔 탐색 ------------------------------
class StateCache:
    """질의 프롬프트 -> Qwen 4B 은닉 상태 [4층, 2(end,mean), H] fp16 캐시 + 4B 추출 캐시."""

    def __init__(self, enc):
        self.enc = enc
        self.states = {}
        self.ext = {}
        self.stats = {"encoded": 0, "extracted": 0}

    def get(self, prompts):
        miss = list(dict.fromkeys(p for p in prompts if p not in self.states))
        if miss:
            r = self.enc.encode_queries(miss, desc="beam_q")
            for i, p in enumerate(miss):
                self.states[p] = np.stack([r["end"][:, i], r["mean"][:, i]], 1)
            self.stats["encoded"] += len(miss)
        return [self.states[p] for p in prompts]

    def extract(self, ctx, pairs):
        """pairs: [(qi, pool_idx)] -> 추출 문자열 (<=16토큰 탐욕)."""
        import qwen_encoder as Q
        miss = list(dict.fromkeys(p for p in pairs if (ctx.ds, p) not in self.ext))
        if miss:
            prompts = []
            for qi, pi in miss:
                pp = ctx.paras[pi]
                prompts.append(Q.extract_prompt(ctx.qs[qi]["question"], pp["title"], pp["text"]))
            outs = self.enc.generate(prompts, max_new_tokens=16, max_bs=24)
            for p, o in zip(miss, outs):
                self.ext[(ctx.ds, p)] = Q.clean_extraction(o)
            self.stats["extracted"] += len(miss)
        return [self.ext[(ctx.ds, p)] for p in pairs]


class DenseScorer:
    """헤드 점수. kind in rbs|tbg|tbp. qfeat_tf: 교사강제 질의 특징(전이순) 중 첫 홉(k=1) 행을 경로 ()에 사용."""

    def __init__(self, kind, head, Kemb, tau, layer, pooling, ctx, cache, qfeat_tf):
        self.kind, self.head, self.Kemb, self.tau = kind, head, Kemb, tau
        self.li = E.LAYERS.index(layer)
        self.pi = 0 if pooling == "end" else 1
        self.ctx, self.cache, self.qtf = ctx, cache, qfeat_tf

    @torch.no_grad()
    def logits(self, items):
        import qwen_encoder as Q
        ctx = self.ctx
        feats = [None] * len(items)
        need = []
        for i, (qi, path) in enumerate(items):
            k = len(path) + 1
            if self.kind == "tbg" or k == 1:
                feats[i] = self.qtf[ctx.tf_index[(qi, k)]]
            else:
                need.append(i)
        if need:
            if self.kind == "rbs":
                prompts = []
                for i in need:
                    qi, path = items[i]
                    ev = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in path]
                    prompts.append(Q.query_prompt(ctx.qs[qi]["question"], ev))
            else:
                pairs = [(items[i][0], p) for i in need for p in items[i][1]]
                exs = iter(self.cache.extract(ctx, pairs))
                prompts = []
                for i in need:
                    qi, path = items[i]
                    prompts.append(Q.tb_prompt(ctx.qs[qi]["question"], [next(exs) for _ in path]))
            for i, st in zip(need, self.cache.get(prompts)):
                feats[i] = st[self.li, self.pi]
        x = torch.as_tensor(np.stack([np.asarray(f) for f in feats]), device=DEV)
        qe = self.head.q_embed(x)
        from s1_models import sim
        return sim(qe, self.Kemb) / self.tau


class MiniScorer:
    def __init__(self, ml, Demb, tau, ctx):
        self.ml, self.Demb, self.tau, self.ctx = ml, Demb, tau, ctx
        self.cache = {}

    @torch.no_grad()
    def logits(self, items):
        ctx = self.ctx
        keys = [(qi, tuple(path)) for qi, path in items]
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if miss:
            q_items = []
            for qi, path in miss:
                ev = [(ctx.paras[p]["title"], ctx.paras[p]["text"]) for p in reversed(path)]
                q_items.append((ctx.qs[qi]["question"], ev))
            qm = self.ml.query_matrix(q_items, count=True)
            for k, v in zip(miss, qm):
                self.cache[k] = v
        qe = torch.stack([self.cache[k] for k in keys])
        return (qe @ self.Demb.T) / self.tau


class BM25Scorer:
    """mode: static | gold | prac. 점수는 /2.0 로 로짓화 (고정, 비튜닝)."""

    def __init__(self, mode, ctx, cache=None):
        self.mode, self.ctx, self.cache = mode, ctx, cache

    def logits(self, items):
        ctx = self.ctx
        texts = []
        if self.mode == "prac":
            pairs = [(qi, p) for qi, path in items for p in path]
            exs = iter(self.cache.extract(ctx, pairs) if pairs else [])
        for qi, path in items:
            q = ctx.qs[qi]["question"]
            if self.mode == "gold":
                q = q + " " + " ".join(C.gold_answers(ctx.qs[qi], len(path) + 1))
            elif self.mode == "prac":
                q = q + " " + " ".join(next(exs) for _ in path)
            texts.append(q)
        S = np.stack([ctx.bm25.score(t) for t in texts])
        return torch.as_tensor(S, device=DEV) / 2.0


def beam_search(ctx, scorer, scale, graph="none", lam=0.0, B=4, qsel=None):
    """반환 chains[qi] = [(path, logprob)] (최종 H단계 완료 체인, 점수 내림차순)."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    beams = {qi: [((), 0.0)] for qi in qsel}
    maxH = max(ctx.qs[qi]["hop"] for qi in qsel)
    cm_all = ctx.cand[scale]
    for step in range(maxH):
        act = [(qi, path, lp) for qi in qsel if ctx.qs[qi]["hop"] > step for path, lp in beams[qi]]
        if not act:
            break
        new = {qi: [] for qi in qsel if ctx.qs[qi]["hop"] > step}
        for c0 in range(0, len(act), 512):
            part = act[c0:c0 + 512]
            L = scorer.logits([(qi, path) for qi, path, _ in part]).float()
            qidx = torch.tensor([qi for qi, _, _ in part], device=DEV)
            cm = cm_all[qidx].clone()
            nbm = None
            if graph != "none" and step >= 1:
                nbm = torch.as_tensor(np.stack([ctx.nbr_row(path) for _, path, _ in part]), device=DEV)
            for r, (qi, path, _) in enumerate(part):
                if path:
                    cm[r, torch.as_tensor(path, dtype=torch.long, device=DEV)] = False
            if nbm is not None:
                if graph == "soft":
                    L = L + lam * nbm.float()
                else:
                    cm = cm & nbm
            L = L.masked_fill(~cm, -1e9)
            logp = torch.log_softmax(L, dim=1)
            tv, ti = torch.topk(logp, B, dim=1)
            tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
            cmn_any = cm.any(1).cpu().numpy()
            for r, (qi, path, lp) in enumerate(part):
                if not cmn_any[r]:
                    continue
                for v, ix in zip(tv[r], ti[r]):
                    if v <= -1e8:
                        continue
                    new[qi].append((path + (int(ix),), lp + float(v)))
        for qi, lst in new.items():
            lst.sort(key=lambda x: -x[1])
            beams[qi] = lst[:B]
    return {qi: beams[qi] for qi in qsel}


def fill_memory(ctx, qi, chains, budget):
    mem = []
    used = 0
    for path, _ in chains:
        for p in path:
            if p in mem:
                continue
            nt = int(ctx.ntok[p])
            if used + nt > budget:
                return mem
            mem.append(p)
            used += nt
    return mem


def static_memory(ctx, scorer, scale, qsel, budget):
    S = scorer.logits([(qi, ()) for qi in qsel]).float()
    cm = ctx.cand[scale][torch.tensor(qsel, device=DEV)]
    S = S.masked_fill(~cm, -1e9)
    order = torch.argsort(S, dim=1, descending=True)[:, :64].cpu().numpy()
    out = {}
    for r, qi in enumerate(qsel):
        mem, used = [], 0
        for p in order[r]:
            nt = int(ctx.ntok[p])
            if used + nt > budget:
                break
            mem.append(int(p))
            used += nt
        out[qi] = mem
    return out


def chain_outcomes(ctx, mem_by_q, qsel):
    """memory 목록 -> 문항별 (완결 여부, 지지 재현율)."""
    comp, rec = {}, {}
    for qi in qsel:
        cp = set(ctx.qs[qi]["chain_pool"])
        m = set(mem_by_q[qi])
        comp[qi] = int(cp <= m)
        rec[qi] = len(cp & m) / len(cp)
    return comp, rec


def eval_method_chains(ctx, scorer, scale, graph="none", lam=0.0, static=False, qsel=None):
    """반환: {budget: {"comp": {qi:0/1}, "rec": {qi:frac}}}, top1 완결 정보."""
    qsel = list(range(ctx.nq)) if qsel is None else list(qsel)
    out = {}
    t0 = time.time()
    if static:
        for bn, b in BUDGETS.items():
            mem = static_memory(ctx, scorer, scale, qsel, b)
            c, r = chain_outcomes(ctx, mem, qsel)
            out[bn] = {"comp": c, "rec": r}
        out["seconds"] = time.time() - t0
        return out
    chains = beam_search(ctx, scorer, scale, graph, lam, qsel=qsel)
    for bn, b in BUDGETS.items():
        mem = {qi: fill_memory(ctx, qi, chains[qi], b) for qi in qsel}
        c, r = chain_outcomes(ctx, mem, qsel)
        out[bn] = {"comp": c, "rec": r}
    top1 = {}
    for qi in qsel:
        cp = set(ctx.qs[qi]["chain_pool"])
        top1[qi] = int(bool(chains[qi]) and cp <= set(chains[qi][0][0]))
    out["top1"] = top1
    out["seconds"] = time.time() - t0
    return out


def rate(outs, qis, hops=None, ctx=None):
    qis = [qi for qi in qis if hops is None or ctx.qs[qi]["hop"] in hops]
    return float(np.mean([outs[qi] for qi in qis])) * 100 if qis else float("nan")


def cluster_bootstrap_diff(a, b, comps, n_boot=10000, seed=E.SEED):
    """a,b: 쌍 결과 배열(같은 문항 순서), comps: 문항별 군집(성분) 라벨. 군집 단위 복원추출.
    반환 평균차(%p), 95% CI, 하한>0 여부, wins/losses."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    comps = np.asarray(comps)
    uniq, inv = np.unique(comps, return_inverse=True)
    G = len(uniq)
    sa = np.bincount(inv, weights=a, minlength=G)
    sb = np.bincount(inv, weights=b, minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(float)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, G, size=(n_boot, G))
    num = (sa[idx] - sb[idx]).sum(1)
    den = cnt[idx].sum(1)
    d = num / den * 100
    pt = float((a - b).mean() * 100)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff_pp": pt, "ci95": [float(lo), float(hi)], "n": int(len(a)), "clusters": int(G),
            "wins": int(((a == 1) & (b == 0)).sum()), "losses": int(((a == 0) & (b == 1)).sum()),
            "ci_lower_gt_0": bool(lo > 0)}


def cluster_bootstrap_rate(a, comps, n_boot=10000, seed=E.SEED):
    a = np.asarray(a, float)
    uniq, inv = np.unique(np.asarray(comps), return_inverse=True)
    G = len(uniq)
    sa = np.bincount(inv, weights=a, minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(float)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, G, size=(n_boot, G))
    d = sa[idx].sum(1) / cnt[idx].sum(1) * 100
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"rate": float(a.mean() * 100), "ci95": [float(lo), float(hi)]}
