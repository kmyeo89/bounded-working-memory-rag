"""무누출 연결성분 3분할 + 중첩 다규모 풀 구축 (SPRINT1_SPEC v1.1 §3). 시드 20261207.

산출 (${SLPM_ARCHIVE_ROOT:-./data}/latent_working_memory_s1/splits/):
  probe_dev.json, probe_dev_pool.json, probe_dev_subpool.npz
  private/holdout_eval.json, private/holdout_eval_pool.json, private/holdout_eval_subpool.npz
  train_sample.json, train_corpus.json, protected_support_hashes.json, SPLIT_MANIFEST.json
토큰 수는 Qwen3 tokenizer 기준 `len(encode(title\\ntext)) + 6` (문단 ID 접두 오버헤드 포함 근사)이다.
"""
import argparse
import collections
import math
import sys

import numpy as np

import env_setup as E


def build_components(rows):
    n = len(rows)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    row_keys = []
    for i, d in enumerate(rows):
        keys = ["S" + str(s["id"]) for s in d["question_decomposition"]]
        keys += ["P" + E.para_hash(p["title"], p["paragraph_text"]) for p in d["paragraphs"] if p["is_supporting"]]
        keys += ["Q" + E.text_hash(s["question"]) for s in d["question_decomposition"] if "#" not in s["question"]]
        row_keys.append(keys)
        for k in keys:
            if k in owner:
                ra, rb = find(i), find(owner[k])
                if ra != rb:
                    parent[ra] = rb
            else:
                owner[k] = i
    comp_of = [find(i) for i in range(n)]
    comps = collections.defaultdict(list)
    for i, c in enumerate(comp_of):
        comps[c].append(i)
    return comp_of, comps, row_keys


def assign_eval(cands, hop_of, targets, rng_seed, taken, size_cap):
    """성분 단위 탐욕 배정. 홉별로 별도 성분 집합을 고른다 (4홉 → 3홉 → 2홉).

    - 4홉 문항은 12개 성분에만 몰려 있으므로 4홉 문항이 있는 성분에서 4홉만 쓴다(최대 4홉 목표의 1.5배까지).
    - 2·3홉은 4홉 문항이 없는 작은 성분(size_cap 이하)에서 뽑아 군집 부트스트랩의 군집 수를 최대화한다.
    - 선택된 성분 중 해당 홉이 아닌 문항, 홉 목표 초과분은 어느 분할에도 쓰지 않는다(학습 풀로 되돌리지 않음).
    """
    rng = np.random.RandomState(rng_seed)
    order = list(range(len(cands)))
    rng.shuffle(order)
    cur = collections.Counter()
    chosen = {2: [], 3: [], 4: []}
    for h in (4, 3, 2):
        for ci in order:
            if cur[h] >= targets[h]:
                break
            cid, mem = cands[ci]
            if cid in taken:
                continue
            c_h = sum(1 for i in mem if hop_of[i] == h)
            if c_h == 0:
                continue
            has4 = any(hop_of[i] == 4 for i in mem)
            if h == 4:
                if cur[4] + c_h > targets[4] * 1.5:
                    continue
            else:
                if has4 or len(mem) > size_cap:
                    continue
            chosen[h].append(cid)
            taken.add(cid)
            cur[h] += c_h
    ok = all(cur[h] >= targets[h] for h in targets)
    return ok, chosen, cur


def subsample_rows(chosen, comp_members, hop_of, targets, seed):
    rng = np.random.RandomState(seed)
    out = []
    for h in (2, 3, 4):
        pool = sorted(i for c in chosen[h] for i in comp_members[c] if hop_of[i] == h)
        pick = rng.choice(len(pool), size=targets[h], replace=False)
        out += [pool[j] for j in sorted(pick)]
    return sorted(out)

def make_question(d, comp_id):
    paras = [{"idx": p["idx"], "title": p["title"], "text": p["paragraph_text"],
              "h": E.para_hash(p["title"], p["paragraph_text"]), "sup": bool(p["is_supporting"])}
             for p in d["paragraphs"]]
    chain = E.hop_chain(d)
    return {
        "qid": d["id"], "hop": len(chain), "question": d["question"], "answer": d["answer"],
        "aliases": d.get("answer_aliases", []), "comp": "C%d" % comp_id, "paras": paras, "chain": chain,
        "chain_h": [paras[i]["h"] for i in chain],
        "steps": [{"q": s["question"], "a": s["answer"], "idx": s["paragraph_support_idx"]}
                  for s in d["question_decomposition"]],
    }


def build_pool(name, questions, reserve_hashes, hash2para, tok, seed, min_tokens=1_000_000):
    hashes = []
    index = {}
    for q in questions:
        q["own_pool"] = []
        for p in q["paras"]:
            if p["h"] not in index:
                index[p["h"]] = len(hashes)
                hashes.append(p["h"])
            q["own_pool"].append(index[p["h"]])
        q["chain_pool"] = [index[h] for h in q["chain_h"]]
    ntok_cache = {}

    def ntok_of(hs):
        todo = [h for h in hs if h not in ntok_cache]
        if todo:
            ts = E.count_tokens(tok, [E.passage_block(*hash2para[h]) for h in todo])
            for h, t in zip(todo, ts):
                ntok_cache[h] = t + 6
        return [ntok_cache[h] for h in hs]

    ntoks = ntok_of(hashes)
    total = sum(ntoks)
    pad_pool = sorted(reserve_hashes)
    np.random.RandomState(seed).shuffle(pad_pool)
    pad_added = 0
    pos = 0
    margin = int(min_tokens * 1.03)
    while total < margin and pos < len(pad_pool):
        chunk = pad_pool[pos:pos + 500]
        pos += 500
        cts = ntok_of(chunk)
        for h, t in zip(chunk, cts):
            if total >= margin:
                break
            index[h] = len(hashes)
            hashes.append(h)
            ntoks.append(t)
            total += t
            pad_added += 1
    pool = {"name": name, "paragraphs": [{"h": h, "title": hash2para[h][0], "text": hash2para[h][1], "ntok": t}
                                         for h, t in zip(hashes, ntoks)],
            "total_tokens": int(total), "padding_paragraphs": pad_added, "own_unique": len(hashes) - pad_added}
    return pool, ntoks


def build_subpools(name, questions, ntoks, seed):
    """문항별 32K ⊂ 256K ⊂ 1M(전체 풀) 엄격 중첩 서브풀: 원 20문단 + 시드 고정 무작위 순열 접두."""
    n_pool = len(ntoks)
    nt = np.asarray(ntoks, dtype=np.int64)
    nq = len(questions)
    perm = -np.ones((nq, n_pool), dtype=np.int32)
    own = -np.ones((nq, 20), dtype=np.int32)
    n32 = np.zeros(nq, dtype=np.int32)
    n256 = np.zeros(nq, dtype=np.int32)
    tok32 = np.zeros(nq, dtype=np.int64)
    tok256 = np.zeros(nq, dtype=np.int64)
    for qi, q in enumerate(questions):
        o = sorted(set(q["own_pool"]), key=q["own_pool"].index)
        own[qi, :len(o)] = o
        others = np.setdiff1d(np.arange(n_pool, dtype=np.int32), np.asarray(o, dtype=np.int32))
        rs = np.random.RandomState((seed * 1000003 + qi * 7919 + (1 if name == "probe_dev" else 2)) % (2 ** 31))
        p = others[rs.permutation(len(others))]
        perm[qi, :len(p)] = p
        base = int(nt[o].sum())
        cum = base + np.cumsum(nt[p])
        m32 = int(np.searchsorted(cum, 32_000, side="left")) + 1
        m256 = int(np.searchsorted(cum, 256_000, side="left")) + 1
        n32[qi], n256[qi] = m32, m256
        tok32[qi] = cum[m32 - 1]
        tok256[qi] = cum[m256 - 1]
    return {"perm": perm, "own": own, "n32": n32, "n256": n256, "tok32": tok32, "tok256": tok256}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_attempts", type=int, default=500)
    args = ap.parse_args()
    E.log("split_data 시작", "split_data")
    rows = E.load_rows()
    hop_of = [len(d["question_decomposition"]) for d in rows]
    comp_of, comps, row_keys = build_components(rows)
    id2i = {d["id"]: i for i, d in enumerate(rows)}
    demo_comps_all = {comp_of[id2i[x]] for x in E.DEMO_IDS}
    giant = max(comps, key=lambda c: len(comps[c]))
    # 명세 모순 처리: 시연 문항 일부가 최대 성분(train 고정)에 속하므로, 최대 성분은 train에 두되
    # 시연 문항 자체만 개별 제외하고, 나머지 시연 성분은 통째로 제외한다.
    demo_in_giant = sorted(id2i[x] for x in E.DEMO_IDS if comp_of[id2i[x]] == giant)
    demo_comps = demo_comps_all - {giant}
    excluded_rows = sorted(set(i for c in demo_comps for i in comps[c]) | set(demo_in_giant))
    E.log("성분 %d개, 최대 성분 %d문항, 시연 성분 %d개(%d문항) 제외" % (
        len(comps), len(comps[giant]), len(demo_comps), len(excluded_rows)), "split_data")
    cands = [(c, m) for c, m in comps.items() if c != giant and c not in demo_comps]
    cands.sort(key=lambda x: x[0])

    hold_t = {2: 200, 3: 250, 4: 150}
    probe_t = {2: 100, 3: 120, 4: 80}
    ok = False
    for t in range(args.max_attempts):
        cap = (40, 100, 400, 100000)[min(3, t // 50)]
        taken = set()
        ok1, hold_c, hold_cnt = assign_eval(cands, hop_of, hold_t, E.SEED + t, taken, cap)
        ok2, probe_c, probe_cnt = assign_eval(cands, hop_of, probe_t, E.SEED + 100003 + t, taken, cap)
        if ok1 and ok2:
            ok = True
            break
    if not ok:
        raise SystemExit("분할 목표를 만족하는 성분 배정 실패 (max_attempts 초과)")
    E.log("성분 배정 성공(시도 %d, 크기상한 %d): holdout %s, probe %s" % (t, cap, dict(hold_cnt), dict(probe_cnt)), "split_data")
    comp_members = dict(comps)
    hold_rows = subsample_rows(hold_c, comp_members, hop_of, hold_t, E.SEED + 31)
    probe_rows = subsample_rows(probe_c, comp_members, hop_of, probe_t, E.SEED + 37)
    all_hold = [c for h in hold_c for c in hold_c[h]]
    all_probe = [c for h in probe_c for c in probe_c[h]]
    eval_comp_rows = {i for c in all_hold + all_probe for i in comp_members[c]}
    eval_set = set(hold_rows) | set(probe_rows)
    discarded = sorted(eval_comp_rows - eval_set)
    excl_set = set(excluded_rows)
    train_rows = [i for i in range(len(rows)) if i not in eval_comp_rows and i not in excl_set]
    E.log("평가 성분 내 미사용(버림) 문항 %d, 학습 풀 %d" % (len(discarded), len(train_rows)), "split_data")

    # 분할 간 연결 키 중복 검사
    def keyset(idx):
        s = set()
        for i in idx:
            s.update(row_keys[i])
        return s
    kh, kp, kt = keyset(hold_rows), keyset(probe_rows), keyset(train_rows)
    overlap = {"holdout&probe": len(kh & kp), "holdout&train": len(kh & kt), "probe&train": len(kp & kt)}
    comps_overlap = {"holdout&probe": len({comp_of[i] for i in hold_rows} & {comp_of[i] for i in probe_rows}),
                     "holdout&train": len({comp_of[i] for i in hold_rows} & {comp_of[i] for i in train_rows}),
                     "probe&train": len({comp_of[i] for i in probe_rows} & {comp_of[i] for i in train_rows})}
    E.log("연결키 중복 %s, 성분 중복 %s" % (overlap, comps_overlap), "split_data")
    if any(overlap.values()) or any(comps_overlap.values()):
        raise SystemExit("분할 간 누출 검출")

    # 전체 문단 해시 / 지지 해시
    hash2para = {}
    support_all = set()
    row_para_hashes = []
    for d in rows:
        hs = []
        for p in d["paragraphs"]:
            h = E.para_hash(p["title"], p["paragraph_text"])
            hs.append(h)
            if h not in hash2para:
                hash2para[h] = (p["title"], p["paragraph_text"])
            if p["is_supporting"]:
                support_all.add(h)
        row_para_hashes.append(hs)
    protected = set()
    eval_pool_hashes = set()
    for i in eval_set:
        for p, h in zip(rows[i]["paragraphs"], row_para_hashes[i]):
            eval_pool_hashes.add(h)
            if p["is_supporting"]:
                protected.add(h)
    reserve = {h for h in hash2para if h not in support_all and h not in eval_pool_hashes
               and int(h, 16) % 2 == 0}
    E.log("고유 문단 %d, 보호 지지 해시 %d, 평가 풀 해시 %d, 패딩 예비 %d" % (
        len(hash2para), len(protected), len(eval_pool_hashes), len(reserve)), "split_data")

    tok = E.get_tokenizer()
    probe_q = [make_question(rows[i], comp_of[i]) for i in probe_rows]
    hold_q = [make_question(rows[i], comp_of[i]) for i in hold_rows]
    probe_pool, probe_nt = build_pool("probe_dev", probe_q, reserve, hash2para, tok, E.SEED + 11)
    hold_pool, hold_nt = build_pool("holdout_eval", hold_q, reserve, hash2para, tok, E.SEED + 23)
    probe_sub = build_subpools("probe_dev", probe_q, probe_nt, E.SEED)
    hold_sub = build_subpools("holdout_eval", hold_q, hold_nt, E.SEED)
    E.log("probe 풀 %d문단/%d토큰, holdout 풀 %d문단/%d토큰" % (
        len(probe_nt), probe_pool["total_tokens"], len(hold_nt), hold_pool["total_tokens"]), "split_data")

    # 학습 표본 (층화) 및 코퍼스
    rng = np.random.RandomState(E.SEED + 7)
    tr_by_hop = {h: [i for i in train_rows if hop_of[i] == h] for h in (2, 3, 4)}
    tr_target = {2: 1600, 3: 1700, 4: 900}
    train_sel = []
    for h in (2, 3, 4):
        pick = rng.choice(len(tr_by_hop[h]), size=min(tr_target[h], len(tr_by_hop[h])), replace=False)
        train_sel += [tr_by_hop[h][j] for j in sorted(pick)]
    train_sel.sort()
    train_q = [make_question(rows[i], comp_of[i]) for i in train_sel]
    corp = {}
    for q in train_q:
        for p in q["paras"]:
            corp.setdefault(p["h"], {"h": p["h"], "title": p["title"], "text": p["text"]})
    neg_block = protected | eval_pool_hashes | reserve
    corpus = []
    for h, v in corp.items():
        v["neg_ok"] = h not in neg_block
        corpus.append(v)
    corpus.sort(key=lambda v: v["h"])
    exposure = sum(1 for v in corpus if v["neg_ok"] and v["h"] in protected)
    reserve_exposure = sum(1 for v in corpus if v["neg_ok"] and v["h"] in reserve)
    # 학습 정답(지지) 문단이 평가 지지 문단과 겹치는지
    train_sup = {h for q in train_q for h in q["chain_h"]}
    sup_overlap = len(train_sup & protected)
    pool_train_support = sum(1 for p in probe_pool["paragraphs"] + hold_pool["paragraphs"]
                             if p["h"] in train_sup)

    S = E.SPLITS
    E.jdump(probe_q, S + "/probe_dev.json")
    E.jdump(probe_pool, S + "/probe_dev_pool.json")
    np.savez_compressed(S + "/probe_dev_subpool.npz", **probe_sub)
    E.jdump(hold_q, E.PRIVATE + "/holdout_eval.json")
    E.jdump(hold_pool, E.PRIVATE + "/holdout_eval_pool.json")
    np.savez_compressed(E.PRIVATE + "/holdout_eval_subpool.npz", **hold_sub)
    E.jdump(train_q, S + "/train_sample.json")
    E.jdump(corpus, S + "/train_corpus.json")
    E.jdump(sorted(protected), S + "/protected_support_hashes.json")

    def hopcount(qs):
        return dict(collections.Counter(q["hop"] for q in qs))

    def pool_stats(pool, sub):
        return {"paragraphs": len(pool["paragraphs"]), "total_tokens": pool["total_tokens"],
                "padding_paragraphs": pool["padding_paragraphs"], "own_unique": pool["own_unique"],
                "sub32k_tokens_min_max": [int(sub["tok32"].min()), int(sub["tok32"].max())],
                "sub256k_tokens_min_max": [int(sub["tok256"].min()), int(sub["tok256"].max())]}
    manifest = {
        "seed": E.SEED, "attempt": t, "size_cap": cap, "rows_total": len(rows), "demo_components_excluded": len(demo_comps),
        "demo_rows_excluded": len(excluded_rows), "eval_component_rows_discarded": len(discarded), "demo_questions_in_giant_removed_individually": len(demo_in_giant), "giant_component_rows": len(comps[giant]),
        "components_total": len(comps), "hidden_state_convention": E.HIDDEN_STATE_CONVENTION,
        "token_count_rule": "len(encode(title\\ntext)) + 6 (Qwen3 tokenizer)",
        "probe_dev": {"questions": len(probe_q), "by_hop": hopcount(probe_q),
                      "components": len({comp_of[i] for i in probe_rows}), "pool": pool_stats(probe_pool, probe_sub)},
        "holdout_eval": {"questions": len(hold_q), "by_hop": hopcount(hold_q), "components": len({comp_of[i] for i in hold_rows}),
                         "component_ids": sorted({"C%d" % comp_of[i] for i in hold_rows}),
                         "support_hash_count": len({h for q in hold_q for h in q["chain_h"]}),
                         "support_hash_digest": E.text_hash(" ".join(sorted({h for q in hold_q for h in q["chain_h"]}))),
                         "pool": pool_stats(hold_pool, hold_sub),
                         "note": "원문/정답은 splits/private/holdout_eval.json 에 격리"},
        "train_pool": {"questions": len(train_rows), "by_hop": dict(collections.Counter(hop_of[i] for i in train_rows)),
                       "sample_questions": len(train_q), "sample_by_hop": hopcount(train_q),
                       "corpus_paragraphs": len(corpus), "corpus_neg_ok": sum(1 for v in corpus if v["neg_ok"])},
        "leak_checks": {"connection_key_overlap": overlap, "component_overlap": comps_overlap,
                        "protected_support_hashes": len(protected),
                        "neg_ok_paragraphs_in_protected": exposure,
                        "neg_ok_paragraphs_in_padding_reserve": reserve_exposure,
                        "train_sample_support_hashes_in_protected": sup_overlap,
                        "eval_pool_paragraphs_that_are_train_sample_support": pool_train_support},
        "files": {},
    }
    for fn in ("probe_dev.json", "probe_dev_pool.json", "probe_dev_subpool.npz", "train_sample.json",
               "train_corpus.json", "protected_support_hashes.json"):
        manifest["files"][fn] = E.sha256_file(S + "/" + fn)
    for fn in ("holdout_eval.json", "holdout_eval_pool.json", "holdout_eval_subpool.npz"):
        manifest["files"]["private/" + fn] = E.sha256_file(E.PRIVATE + "/" + fn)
    E.jdump(manifest, S + "/SPLIT_MANIFEST.json")
    E.log("완료. 누출 검사: %s" % manifest["leak_checks"], "split_data")
    print(json_summary(manifest))


def json_summary(m):
    import json
    keep = {k: m[k] for k in ("probe_dev", "holdout_eval", "train_pool", "leak_checks") if k in m}
    keep["holdout_eval"] = {k: v for k, v in keep["holdout_eval"].items() if k != "component_ids"}
    return json.dumps(keep, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
