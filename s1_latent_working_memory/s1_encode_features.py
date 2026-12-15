"""S1 특징 추출 (SPRINT1_SPEC v1.1 §5-1~3): 배치 right-padding 순전파로 Qwen3-4B 은닉 상태 추출.

산출 (${SLPM_ARCHIVE_ROOT:-./data}/latent_working_memory_s1/features/):
  para_{ds}_L{layer}_{end|mean|seg}.npy   문단 키 (끝 토큰 / 본문 평균 / 접두 구간 끝 3노드) ds in train|probe|hold
  q{rbs|tbg|tbp}_{ds}_L{layer}_{end|mean}.npy   홉별 교사강제 질의 상태 (전이 순서 = s1_common.transitions)
  extract_{ds}.json   정답 체인 문단에 대한 4B <=16토큰 탐욕 추출 (probe/hold)
  graph_{ds}.npz      풀 문단 그래프 간선 (probe/hold)
  FEATURE_META.json
실행: python s1_encode_features.py [--ds train probe hold] [--force]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import env_setup as E
import s1_common as C
import qwen_encoder as Q
import graph_edges as G


def save_layers(arr, ds, what, kind):
    for li, l in enumerate(E.LAYERS):
        np.save(C.feat_path(ds, what, l, kind), arr[li])


def encode_unique(enc, prompts, desc):
    uniq = {}
    for p in prompts:
        uniq.setdefault(p, len(uniq))
    ulist = list(uniq)
    r = enc.encode_queries(ulist, desc=desc)
    idx = np.asarray([uniq[p] for p in prompts])
    return {"end": r["end"][:, idx], "mean": r["mean"][:, idx]}, len(ulist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["probe", "train", "hold"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit_para", type=int, default=0, help="스모크용 문단 수 제한")
    args = ap.parse_args()
    enc = Q.QwenEncoder()
    meta = {"hidden_state_convention": E.HIDDEN_STATE_CONVENTION, "layers": list(E.LAYERS), "dtype": "float16",
            "mean_pool": "첫 토큰 제외 본문 토큰 평균(질의는 전체 토큰)", "datasets": {}}
    for ds in args.ds:
        t0 = time.time()
        qs, paras, sub = C.load_ds(ds)
        info = {"questions": len(qs), "paragraphs": len(paras)}
        done_para = os.path.exists(C.feat_path(ds, "para", E.LAYERS[-1], "seg")) and not args.force
        if not done_para:
            items = [(p["title"], p["text"]) for p in paras]
            if args.limit_para:
                items = items[:args.limit_para]
            r = enc.encode_passages(items, desc="para_" + ds)
            for kind in ("end", "mean", "seg"):
                save_layers(r[kind], ds, "para", kind)
            info["para_encode_seconds"] = time.time() - t0
            E.log("%s 문단 인코딩 완료 %d (%.0fs)" % (ds, len(items), time.time() - t0), "encode")
        # 정답 체인 문단 추출 (probe/hold): 4B 탐욕 생성 <=16토큰
        ex = None
        if ds in ("probe", "hold"):
            exp = C.extract_path(ds)
            if os.path.exists(exp) and not args.force:
                ex = E.jload(exp)
            else:
                prompts, keys = [], []
                for q in qs:
                    for j in range(1, q["hop"]):
                        p = q["paras"][q["chain"][j - 1]]
                        prompts.append(Q.extract_prompt(q["question"], p["title"], p["text"]))
                        keys.append((q["qid"], j))
                outs = enc.generate(prompts, max_new_tokens=16, max_bs=24)
                ex = {}
                for (qid, j), o in zip(keys, outs):
                    ex.setdefault(qid, {})[str(j)] = Q.clean_extraction(o)
                E.jdump(ex, exp)
                info["extractions"] = len(keys)
        # 질의 상태
        trs = C.transitions(qs)
        if not os.path.exists(C.feat_path(ds, "qrbs", E.LAYERS[-1], "end")) or args.force:
            rbs = [Q.query_prompt(qs[qi]["question"], C.gold_evidence(qs[qi], k)) for qi, k in trs]
            r, nu = encode_unique(enc, rbs, "qrbs_" + ds)
            for kind in ("end", "mean"):
                save_layers(r[kind], ds, "qrbs", kind)
            tbg = [Q.tb_prompt(qs[qi]["question"], C.gold_answers(qs[qi], k)) for qi, k in trs]
            r, nu2 = encode_unique(enc, tbg, "qtbg_" + ds)
            for kind in ("end", "mean"):
                save_layers(r[kind], ds, "qtbg", kind)
            info["query_transitions"] = len(trs)
            if ex is not None:
                tbp = []
                for qi, k in trs:
                    q = qs[qi]
                    tbp.append(Q.tb_prompt(q["question"], [ex[q["qid"]][str(j)] for j in range(1, k)]))
                r, nu3 = encode_unique(enc, tbp, "qtbp_" + ds)
                for kind in ("end", "mean"):
                    save_layers(r[kind], ds, "qtbp", kind)
            E.log("%s 질의 상태 완료 %d 전이" % (ds, len(trs)), "encode")
        # 그래프
        if ds in ("probe", "hold") and (not os.path.exists(C.graph_path(ds)) or args.force):
            indptr, indices, st = G.build_edges([p["title"] for p in paras], [p["text"] for p in paras])
            np.savez_compressed(C.graph_path(ds), indptr=indptr, indices=indices)
            info["graph"] = st
            E.log("%s 그래프: %s" % (ds, st), "encode")
        info["seconds"] = time.time() - t0
        meta["datasets"][ds] = info
    mp = E.FEATS + "/FEATURE_META.json"
    old = E.jload(mp) if os.path.exists(mp) else {"datasets": {}}
    old["datasets"].update(meta["datasets"])
    old.update({k: v for k, v in meta.items() if k != "datasets"})
    E.jdump(old, mp)
    enc.close()
    print(json.dumps(old, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
