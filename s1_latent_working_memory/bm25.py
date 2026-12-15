"""순수 numpy BM25 (Okapi, k1=1.2, b=0.75). 외부 패키지 없이 동작."""
import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of in on at to for from by with and or but is are was were be been being as that this
these those it its which who whom whose what when where why how not no do does did has have had he she they them
his her their we you i me my our your than then so such also into over under after before about between during
""".split())


def tokenize(text):
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.n = len(docs)
        self.vocab = {}
        post_docs = []
        post_tfs = []
        dl = np.zeros(self.n, dtype=np.float32)
        for i, d in enumerate(docs):
            toks = tokenize(d)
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
        for t in set(tokenize(query)):
            j = self.vocab.get(t)
            if j is not None:
                s[self.post_ids[j]] += self.post_w[j]
        return s

    def topk(self, query, k, exclude=None):
        s = self.score(query)
        if exclude is not None and len(exclude):
            s[np.asarray(list(exclude), dtype=np.int64)] = -1e9
        k = min(k, self.n)
        idx = np.argpartition(-s, k - 1)[:k]
        return idx[np.lexsort((idx, -s[idx]))]
