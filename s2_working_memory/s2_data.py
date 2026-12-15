"""Sprint 2 데이터 적재, 층화 부분표본 추출, 중첩 규모 컨텍스트 및 순수 numpy BM25."""
import hashlib
import math
import re
from collections import Counter

import numpy as np

import env_setup as E

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of in on at to for from by with and or but is are was were be been being as that this
these those it its which who whom whose what when where why how not no do does did has have had he she they them
his her their we you i me my our your than then so such also into over under after before about between during
""".split())


def tokenize_bm25(text):
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """순수 numpy BM25 (Okapi, k1=1.2, b=0.75)."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.n = len(docs)
        self.vocab = {}
        post_docs = []
        post_tfs = []
        dl = np.zeros(self.n, dtype=np.float32)
        for i, d in enumerate(docs):
            toks = tokenize_bm25(d)
            dl[i] = max(1, len(toks))
            for t, c in Counter(toks).items():
                j = self.vocab.get(t)
                if j is None:
                    j = len(self.vocab)
                    self.vocab[t] = j
                    post_docs.append([])
                    post_tfs.append([])
                post_docs[j].append(i)
                post_tfs[j].append(c)
        avgdl = float(dl.mean()) if self.n else 1.0
        self.post_ids = []
        self.post_w = []
        for j in range(len(post_docs)):
            ids = np.asarray(post_docs[j], dtype=np.int32)
            tf = np.asarray(post_tfs[j], dtype=np.float32)
            df = len(ids)
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            w = idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl[ids] / avgdl))
            self.post_ids.append(ids)
            self.post_w.append(w.astype(np.float32))

    def score(self, query):
        s = np.zeros(self.n, dtype=np.float32)
        for t in set(tokenize_bm25(query)):
            j = self.vocab.get(t)
            if j is not None:
                s[self.post_ids[j]] += self.post_w[j]
        return s


def ds_paths(ds, allow_holdout=False):
    """분할 경로 반환. holdout_eval은 allow_holdout=True(--stage final)일 때만 허용."""
    if ds == "probe":
        return {
            "q": E.S1_SPLITS + "/probe_dev.json",
            "pool": E.S1_SPLITS + "/probe_dev_pool.json",
            "sub": E.S1_SPLITS + "/probe_dev_subpool.npz",
        }
    if ds == "hold":
        if not allow_holdout:
            raise PermissionError("튜닝/개발 중에는 holdout_eval 열람이 금지된다 (allow_holdout=True 필요)")
        return {
            "q": E.S1_PRIVATE + "/holdout_eval.json",
            "pool": E.S1_PRIVATE + "/holdout_eval_pool.json",
            "sub": E.S1_PRIVATE + "/holdout_eval_subpool.npz",
        }
    raise ValueError("지원하지 않는 ds: " + str(ds))


def load_ds(ds, allow_holdout=False):
    p = ds_paths(ds, allow_holdout=allow_holdout)
    qs = E.jload(p["q"])
    pool = E.jload(p["pool"])
    paras = pool if isinstance(pool, list) else pool["paragraphs"]
    sub = dict(np.load(p["sub"]))
    return qs, paras, sub


def stratified_indices(qs, hop_counts, salt="s2_32k_sub"):
    """결정적 해시(sha256(qid + salt)) 기반 홉별 층화 표본 인덱스(원 순서 유지)."""
    chosen = set()
    for h, cnt in sorted(hop_counts.items()):
        cands = [i for i, q in enumerate(qs) if q["hop"] == h]
        cands.sort(key=lambda i: hashlib.sha256((qs[i]["qid"] + salt).encode("utf8")).hexdigest())
        if len(cands) < cnt:
            raise ValueError(f"{h}홉 문항 수 부족: 필요 {cnt}, 보유 {len(cands)}")
        chosen.update(cands[:cnt])
    return [i for i in range(len(qs)) if i in chosen]


def select_smoke_3(qs):
    """2/3/4홉 각 1문항(총 3문항) 결정적 선택."""
    return stratified_indices(qs, {2: 1, 3: 1, 4: 1}, salt="s2_smoke_3")


class S2Ctx:
    """Sprint 2 평가 컨텍스트: 중첩 규모 마스크(32K⊂256K⊂1M), 해시 매핑, 지연 BM25 색인."""

    def __init__(self, ds, qs, paras, sub):
        self.ds = ds
        self.qs = qs
        self.paras = paras
        self.sub = sub
        self.N = len(paras)
        self.nq = len(qs)
        self.ntok = np.asarray([int(p["ntok"]) for p in paras], dtype=np.int64)
        self.h2idx = {p["h"]: i for i, p in enumerate(paras)}
        self.qid2qi = {q["qid"]: i for i, q in enumerate(qs)}
        self.raw_corpus_bytes = sum(len((p["title"] + "\n" + p["text"]).encode("utf8")) for p in paras)
        self.cand = {}
        for sc in E.SCALES:
            m = np.zeros((self.nq, self.N), dtype=bool)
            if sc == "1m":
                m[:] = True
            else:
                n_pad = sub["n32"] if sc == "32k" else sub["n256"]
                for qi in range(self.nq):
                    own = sub["own"][qi]
                    own = own[own >= 0]
                    m[qi, own] = True
                    pr = sub["perm"][qi, :int(n_pad[qi])]
                    m[qi, pr] = True
            self.cand[sc] = m
        self._bm25 = None
        self.bm25_build_seconds = 0.0

    @property
    def bm25(self):
        if self._bm25 is None:
            import time
            t0 = time.time()
            self._bm25 = BM25([p["title"] + "\n" + p["text"] for p in self.paras])
            self.bm25_build_seconds = time.time() - t0
        return self._bm25

    def subpool_32k_indices(self, qi):
        """S1과 동일한 중첩 32K 서브풀(own + perm[:n32])을 결정적 해시 순으로 반환."""
        own = self.sub["own"][qi]
        own = [int(x) for x in own[own >= 0]]
        n32 = int(self.sub["n32"][qi])
        pr = [int(x) for x in self.sub["perm"][qi, :n32]]
        idxs = list(dict.fromkeys(own + pr))
        qid = self.qs[qi]["qid"]
        idxs.sort(key=lambda pi: hashlib.sha256((qid + self.paras[pi]["h"]).encode("utf8")).hexdigest())
        return idxs
