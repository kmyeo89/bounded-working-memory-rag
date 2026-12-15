"""S1 공용: 분할 적재, 전이(transition) 정의, 특징 파일 경로/적재 규약."""
import os

import numpy as np

import env_setup as E

KINDS_Q = ("rbs", "tbg", "tbp")  # RbS 질의 / Text-Bottleneck 교사강제 정답 / Text-Bottleneck 4B 실용 추출


def ds_files(ds):
    """ds in {train, probe, hold} -> 경로 딕셔너리."""
    if ds == "train":
        return {"q": E.SPLITS + "/train_sample.json", "pool": E.SPLITS + "/train_corpus.json", "sub": None}
    if ds == "probe":
        return {"q": E.SPLITS + "/probe_dev.json", "pool": E.SPLITS + "/probe_dev_pool.json",
                "sub": E.SPLITS + "/probe_dev_subpool.npz"}
    if ds == "hold":
        return {"q": E.PRIVATE + "/holdout_eval.json", "pool": E.PRIVATE + "/holdout_eval_pool.json",
                "sub": E.PRIVATE + "/holdout_eval_subpool.npz"}
    raise ValueError(ds)


def load_ds(ds):
    f = ds_files(ds)
    qs = E.jload(f["q"])
    pool = E.jload(f["pool"])
    paras = pool if isinstance(pool, list) else pool["paragraphs"]
    sub = dict(np.load(f["sub"])) if f["sub"] else None
    if ds == "train":
        if E.SMOKE:
            qs = qs[::14]
            keep = sorted({p["h"] for q in qs for p in q["paras"]})
            hk = set(keep)
            paras = [p for p in paras if p["h"] in hk]
        h2i = {p["h"]: i for i, p in enumerate(paras)}
        for q in qs:
            q["own_pool"] = [h2i[p["h"]] for p in q["paras"]]
            q["chain_pool"] = [h2i[h] for h in q["chain_h"]]
    elif E.SMOKE:
        if ds == "hold":
            raise SystemExit("스모크에서는 holdout_eval 을 열람하지 않는다")
        sel = list(range(0, len(qs), 12))
        qs = [qs[i] for i in sel]
        sub = {k: v[sel] for k, v in sub.items()}
    return qs, paras, sub

def transitions(questions):
    """(문항 색인, 홉 k(1..H)) 목록. k번째 홉 질의의 증거는 정답 체인의 앞 k-1개 문단."""
    return [(qi, k) for qi, q in enumerate(questions) for k in range(1, q["hop"] + 1)]


def gold_evidence(q, k):
    """정답 체인 앞 k-1개 문단 (title, text)."""
    out = []
    for j in range(k - 1):
        p = q["paras"][q["chain"][j]]
        out.append((p["title"], p["text"]))
    return out


def gold_answers(q, k):
    return [q["steps"][j]["a"] for j in range(k - 1)]


def feat_path(ds, what, layer, kind):
    return "%s/%s_%s_L%d_%s.npy" % (E.FEATS, what, ds, layer, kind)


def load_para_feat(ds, layer, kind, mmap=True):
    return np.load(feat_path(ds, "para", layer, kind), mmap_mode="r" if mmap else None)


def load_q_feat(ds, qkind, layer, pooling, mmap=True):
    return np.load(feat_path(ds, "q" + qkind, layer, pooling), mmap_mode="r" if mmap else None)


def graph_path(ds):
    return E.FEATS + "/graph_%s.npz" % ds


def extract_path(ds):
    return E.FEATS + "/extract_%s.json" % ds
