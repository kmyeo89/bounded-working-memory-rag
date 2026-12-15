"""Sprint 4 (advisor_revision_s4) Track 2A & Track 3 1M 오픈 아카이브·분할·매니페스트 생성기 (100% CPU 전용).

생성 산출물 (모두 ${SLPM_WORK_ROOT:-./work}/data/ 아래 격리):
1. s4_track2a_splits.json : MuSiQue holdout_eval(n=600, G=53) 결정적 군집상한 cap=8(n=274) & 내포 cap=3(n=135)
2. 2wiki_archive_1m.json, 2wiki_tune_dev.json, 2wiki_iter_val.json, private/2wiki_blind_holdout.json
3. hotpot_archive_1m.json, hotpot_tune_dev.json, hotpot_iter_val.json, private/hotpot_blind_holdout.json
4. SPLIT_MANIFEST_S4.json : 전수 무누수(MuSiQue train_16k 교차 0%), Yes/No 0%, G/G_eff, KS 균등성, SHA-256 봉인
"""
import collections
import hashlib
import json
import math
import os

import s4_env

from datasets import load_dataset
from tokenizers import Tokenizer


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cluster_stats(comps: list[str]) -> dict:
    cnt = collections.Counter(comps)
    n = len(comps)
    g = len(cnt)
    sum_sq = sum(v * v for v in cnt.values())
    g_eff = (float(n * n) / float(sum_sq)) if sum_sq > 0 else 0.0
    max_sz = max(cnt.values()) if cnt else 0
    return {
        "n": int(n),
        "G": int(g),
        "G_eff": round(g_eff, 4),
        "max_cluster_size": int(max_sz),
        "max_cluster_frac": round(float(max_sz) / float(n), 4) if n > 0 else 0.0,
    }


def _ks_uniform_test(positions: list[int], total_n: int) -> dict:
    """[0, total_n) 위 정규화 위치의 1-표본 균등분포 Kolmogorov-Smirnov 검정."""
    if not positions or total_n <= 0:
        return {"n": 0, "ks_d": 0.0, "p_value": 1.0, "quartiles": [0, 0, 0, 0]}
    u = sorted((float(p) + 0.5) / float(total_n) for p in positions)
    n = len(u)
    d_plus = max((i + 1) / n - x for i, x in enumerate(u))
    d_minus = max(x - i / n for i, x in enumerate(u))
    d = max(d_plus, d_minus)
    sq_n = math.sqrt(n)
    lam = (sq_n + 0.12 + 0.11 / sq_n) * d
    if lam <= 0.0:
        pval = 1.0
    else:
        s = 0.0
        for k in range(1, 101):
            term = (-1) ** (k - 1) * math.exp(-2.0 * (k * k) * (lam * lam))
            s += term
            if abs(term) < 1e-12:
                break
        pval = max(0.0, min(1.0, 2.0 * s))
    quarts = [0, 0, 0, 0]
    for x in u:
        quarts[min(3, int(x * 4.0))] += 1
    return {
        "n": int(n),
        "ks_d": round(float(d), 4),
        "p_value": round(float(pval), 4),
        "quartiles": quarts,
    }


def build_track2a_splits() -> dict:
    """MuSiQue holdout_eval(n=600)에서 cap=8 & 내포 cap=3 결정적 군집상한 분할 생성 (원문 미출력)."""
    hold_path = s4_env.S1_PRIVATE + "/holdout_eval.json"
    rows = s4_env.jload(hold_path)
    by_comp = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_comp[str(r["comp"])].append((idx, str(r["qid"]), int(r["hop"])))

    for comp_id in by_comp:
        by_comp[comp_id].sort(key=lambda x: _sha256_str(f"{s4_env.SEED}:t2a:{x[1]}"))

    def _take_cap(cap: int):
        sel = []
        for comp_id in sorted(by_comp.keys()):
            for idx, qid, hop in by_comp[comp_id][:cap]:
                sel.append((idx, qid, comp_id, hop))
        sel.sort(key=lambda x: x[0])
        st = _cluster_stats([x[2] for x in sel])
        hop_cnt = collections.Counter(x[3] for x in sel)
        return {
            "cap": int(cap),
            "indices": [x[0] for x in sel],
            "qids": [x[1] for x in sel],
            "hop_counts": {str(k): int(v) for k, v in sorted(hop_cnt.items())},
            **st,
        }

    cap8 = _take_cap(8)
    cap3 = _take_cap(3)
    assert set(cap3["qids"]) <= set(cap8["qids"]), "cap=3 는 cap=8 의 엄격한 부분집합이어야 함"
    assert cap8["G"] == 53 and cap3["G"] == 53, f"G=53 위반: {cap8['G']}, {cap3['G']}"

    payload = {
        "source": "S1_PRIVATE/holdout_eval.json",
        "seed": s4_env.SEED,
        "cap8": cap8,
        "cap3": cap3,
        "nested_in_cap8": True,
    }
    out_p = s4_env.DATA_DIR + "/s4_track2a_splits.json"
    s4_env.jdump(payload, out_p)
    payload_summary = {
        "path": out_p,
        "sha256": _sha256_file(out_p),
        "cap8": {k: v for k, v in cap8.items() if k not in ("indices", "qids")},
        "cap3": {k: v for k, v in cap3.items() if k not in ("indices", "qids")},
        "nested_in_cap8": True,
    }
    return payload_summary


def _load_musique_train16k_guard():
    """MuSiQue train_16k 전체 문단(해시·정규제목·정규본문) 집합 구축 -> 교차 누수 0% 차단."""
    tq = s4_env.jload(s4_env.P2_WORK + "/data/train_q_16k.json")
    tc = s4_env.jload(s4_env.P2_WORK + "/data/train_corpus_16k.json")
    mus_hashes, mus_titles, mus_texts = set(), set(), set()
    for p in tc:
        mus_hashes.add(p["h"])
        mus_titles.add(s4_env.norm_text(p["title"]))
        mus_texts.add(s4_env.norm_text(p["text"]))
    for q in tq:
        for p in q.get("paras", []):
            mus_hashes.add(p["h"])
            mus_titles.add(s4_env.norm_text(p["title"]))
            mus_texts.add(s4_env.norm_text(p["text"]))
    return mus_hashes, mus_titles, mus_texts


def _extract_candidates(ds_tag: str, mus_guard):
    mus_hashes, mus_titles, mus_texts = mus_guard
    if ds_tag == "2wiki":
        ds = load_dataset("framolfese/2WikiMultihopQA", split="validation")
        allowed_types = ("compositional", "inference", "bridge_comparison")
    elif ds_tag == "hotpot":
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        allowed_types = ("bridge",)
    else:
        raise ValueError(ds_tag)

    kept = []
    extra_paras = []
    excluded_yesno = 0
    excluded_musique = 0

    for r in ds:
        ctx_map = {}
        for t, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            txt = " ".join(s.strip() for s in sents if s and s.strip()).strip()
            if txt:
                ctx_map[t] = txt
                h = s4_env.para_hash(t, txt)
                if (
                    h not in mus_hashes
                    and s4_env.norm_text(t) not in mus_titles
                    and s4_env.norm_text(txt) not in mus_texts
                ):
                    extra_paras.append((t, txt, h))

        if r["type"] not in allowed_types:
            continue
        ans = str(r["answer"]).strip()
        if ans.lower() in ("", "yes", "no"):
            excluded_yesno += 1
            continue

        sup_titles = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if any(t not in ctx_map for t in sup_titles):
            continue

        if ds_tag == "2wiki":
            hop = 4 if r["type"] == "bridge_comparison" else 2
            expected_sups = 4 if hop == 4 else 2
        else:
            hop = 2
            expected_sups = 2
        if len(sup_titles) != expected_sups:
            continue

        # MuSiQue train_16k 교차 누수 검사 (지지 문단 해시·제목·본문)
        if any(
            s4_env.para_hash(t, ctx_map[t]) in mus_hashes
            or s4_env.norm_text(t) in mus_titles
            or s4_env.norm_text(ctx_map[t]) in mus_texts
            for t in sup_titles
        ):
            excluded_musique += 1
            continue

        sup_paras = [(t, ctx_map[t], s4_env.para_hash(t, ctx_map[t])) for t in sup_titles]
        ctx_paras = [(t, txt, s4_env.para_hash(t, txt)) for t, txt in ctx_map.items()]
        kept.append({
            "qid": f"{ds_tag}_{r['id']}",
            "orig_id": str(r["id"]),
            "dataset": ds_tag,
            "qtype": str(r["type"]),
            "hop": int(hop),
            "question": str(r["question"]).strip(),
            "answer": ans,
            "aliases": [ans],
            "supporting_titles": sup_titles,
            "sup_paras": sup_paras,
            "ctx_paras": ctx_paras,
        })

    # 정답 위키 제목 공유 그래프 연결성분 클러스터링
    parent = list(range(len(kept)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_title = collections.defaultdict(list)
    for i, item in enumerate(kept):
        for t in item["supporting_titles"]:
            by_title[s4_env.norm_text(t)].append(i)
    for idxs in by_title.values():
        for x in idxs[1:]:
            union(idxs[0], x)

    cc_groups = collections.defaultdict(list)
    for i in range(len(kept)):
        cc_groups[find(i)].append(i)

    for root, idxs in cc_groups.items():
        min_t = min(s4_env.norm_text(t) for i in idxs for t in kept[i]["supporting_titles"])
        cid = f"{ds_tag}_cc_{_sha256_str(min_t)[:10]}"
        for i in idxs:
            kept[i]["comp"] = cid

    return kept, extra_paras, {"excluded_yesno": excluded_yesno, "excluded_musique": excluded_musique}


def _allocate_disjoint_splits(ds_tag: str, kept: list[dict], per_cc_cap: int = 3):
    """연결성분(comp) 단위 비중첩으로 blind_holdout / tune_dev / iter_val 추출."""
    by_cc = collections.defaultdict(list)
    for item in kept:
        by_cc[item["comp"]].append(item)
    for cid in by_cc:
        by_cc[cid].sort(key=lambda x: _sha256_str(f"{s4_env.SEED}:{ds_tag}:item:{x['qid']}"))

    # 성분 순서 결정적 정렬
    ordered_ccs = sorted(by_cc.keys(), key=lambda c: _sha256_str(f"{s4_env.SEED}:{ds_tag}:cc:{c}"))

    used_ccs = set()

    def _pick_from_ccs(cc_list, target_by_hop: dict[int, int], cap: int):
        picked = []
        rem = dict(target_by_hop)
        # 2wiki의 4홉이 희소하므로 4홉 포함 성분을 먼저 소비하거나 hop 우선순위로 추출
        for cid in cc_list:
            if cid in used_ccs:
                continue
            if all(v <= 0 for v in rem.values()):
                break
            cands = by_cc[cid]
            # 이 성분에서 필요한 hop에 맞는 항목 최대 cap개 선택
            chosen = []
            # 4홉 우선 정렬 (2wiki일 때 4홉 부족 방지)
            cands_sorted = sorted(cands, key=lambda x: (-x["hop"], _sha256_str(f"{s4_env.SEED}:{x['qid']}")))
            for it in cands_sorted:
                if len(chosen) >= cap:
                    break
                h = it["hop"]
                if rem.get(h, 0) > 0:
                    chosen.append(it)
                    rem[h] -= 1
            if chosen:
                used_ccs.add(cid)
                picked.extend(chosen)
        assert all(v == 0 for v in rem.values()), f"{ds_tag} 분할 목표 미달: rem={rem}"
        return picked

    if ds_tag == "2wiki":
        # 4h 보유 성분을 앞쪽에 배치하여 4h 목표 우선 충족
        ccs_with_4h = [c for c in ordered_ccs if any(x["hop"] == 4 for x in by_cc[c])]
        ccs_pure_2h = [c for c in ordered_ccs if not any(x["hop"] == 4 for x in by_cc[c])]
        blind_hold = _pick_from_ccs(ccs_with_4h, {4: 120, 2: 0}, cap=per_cc_cap)
        blind_hold += _pick_from_ccs(ccs_pure_2h, {2: 180}, cap=per_cc_cap)
        tune_dev = _pick_from_ccs(ccs_with_4h, {4: 40, 2: 0}, cap=per_cc_cap)
        tune_dev += _pick_from_ccs(ccs_pure_2h, {2: 60}, cap=per_cc_cap)
        iter_val = _pick_from_ccs(ccs_with_4h, {4: 40, 2: 0}, cap=per_cc_cap)
        iter_val += _pick_from_ccs(ccs_pure_2h, {2: 60}, cap=per_cc_cap)

        # 32K 내포 n=120 (72 2h + 48 4h, G >= 48)
        by_cc_bh = collections.defaultdict(list)
        for it in blind_hold:
            by_cc_bh[it["comp"]].append(it)
        q32 = set()
        for h_target, cnt_target in [(4, 48), (2, 72)]:
            rem_cnt = cnt_target
            # round-robin 1개씩 먼저 추출해 G 최대화
            for pass_k in range(per_cc_cap):
                for cid in sorted(by_cc_bh.keys(), key=lambda c: _sha256_str(f"32k:{c}")):
                    if rem_cnt <= 0:
                        break
                    h_items = [x for x in by_cc_bh[cid] if x["hop"] == h_target and x["qid"] not in q32]
                    if h_items:
                        q32.add(h_items[0]["qid"])
                        rem_cnt -= 1
            assert rem_cnt == 0
    else:
        blind_hold = _pick_from_ccs(ordered_ccs, {2: 300}, cap=per_cc_cap)
        tune_dev = _pick_from_ccs(ordered_ccs, {2: 100}, cap=per_cc_cap)
        iter_val = _pick_from_ccs(ordered_ccs, {2: 100}, cap=per_cc_cap)
        by_cc_bh = collections.defaultdict(list)
        for it in blind_hold:
            by_cc_bh[it["comp"]].append(it)
        q32 = set()
        rem_cnt = 120
        for pass_k in range(per_cc_cap):
            for cid in sorted(by_cc_bh.keys(), key=lambda c: _sha256_str(f"32k:{c}")):
                if rem_cnt <= 0:
                    break
                avail = [x for x in by_cc_bh[cid] if x["qid"] not in q32]
                if avail:
                    q32.add(avail[0]["qid"])
                    rem_cnt -= 1
        assert rem_cnt == 0

    for it in blind_hold:
        it["in_32k_subset"] = (it["qid"] in q32)

    return tune_dev, iter_val, blind_hold


def build_track3_dataset(ds_tag: str, mus_guard, tok_qwen: Tokenizer, target_qwen_tokens: int = 1_150_000) -> dict:
    kept, extra_paras, excl = _extract_candidates(ds_tag, mus_guard)
    tune_dev, iter_val, blind_hold = _allocate_disjoint_splits(ds_tag, kept, per_cc_cap=3)

    # 1M 오픈 아카이브 구성:
    # 1) 3개 분할 문항의 모든 지지 문단(gold) + 동일 문항 디스트랙터 문단 우선 포함
    # 2) target_qwen_tokens (>= 1.15M Qwen tokens -> 타 토크나이저 포함 >= 1.0M 보장) 까지 추가 비오염 문단 채움
    by_h = {}

    def _add_para(title: str, text: str, h: str):
        if h not in by_h:
            by_h[h] = (title, text, h)

    all_eval_items = tune_dev + iter_val + blind_hold
    for it in all_eval_items:
        for t, txt, h in it["sup_paras"]:
            _add_para(t, txt, h)
    for it in all_eval_items:
        for t, txt, h in it["ctx_paras"]:
            # MuSiQue train_16k와 겹치지 않는 비오염 디스트랙터만 편입
            if h not in mus_guard[0] and s4_env.norm_text(t) not in mus_guard[1] and s4_env.norm_text(txt) not in mus_guard[2]:
                _add_para(t, txt, h)

    # 토큰 길이 계산 및 추가 채움
    cur_list = list(by_h.values())
    cur_toks = sum(
        len(e.ids)
        for e in tok_qwen.encode_batch([f"{t}\n{txt}" for t, txt, _ in cur_list])
    )

    if cur_toks < target_qwen_tokens:
        # 결정적 순서로 비오염 extra_paras 추가
        dedup_extra = []
        for t, txt, h in extra_paras:
            if h not in by_h:
                by_h[h] = (t, txt, h)
                dedup_extra.append((t, txt, h))
        dedup_extra.sort(key=lambda x: _sha256_str(f"{ds_tag}:fill:{x[2]}"))
        # 배치 토크나이징으로 부족분 정확히 채움
        bs = 2048
        for i in range(0, len(dedup_extra), bs):
            if cur_toks >= target_qwen_tokens:
                # 초과분은 by_h 에서 제외
                for _, _, h_drop in dedup_extra[i:]:
                    by_h.pop(h_drop, None)
                break
            chunk = dedup_extra[i:i + bs]
            lens = [len(e.ids) for e in tok_qwen.encode_batch([f"{t}\n{txt}" for t, txt, _ in chunk])]
            for j, (t, txt, h) in enumerate(chunk):
                if cur_toks < target_qwen_tokens:
                    cur_toks += lens[j]
                else:
                    by_h.pop(h, None)

    # 아카이브 SHA-256 정렬 및 pid 부여 (0 duplicates)
    sorted_vals = sorted(by_h.values(), key=lambda x: _sha256_str(f"{ds_tag}:order:{x[2]}"))
    encoded_all = tok_qwen.encode_batch([f"{t}\n{txt}" for t, txt, _ in sorted_vals])
    archive = []
    h2pid = {}
    nt_pair_seen = set()
    for pid, ((t, txt, h), enc) in enumerate(zip(sorted_vals, encoded_all)):
        nt_key = (s4_env.norm_text(t), s4_env.norm_text(txt))
        assert nt_key not in nt_pair_seen, "중복 문단 탐지"
        nt_pair_seen.add(nt_key)
        h2pid[h] = pid
        archive.append({
            "pid": int(pid),
            "h": h,
            "title": t,
            "text": txt,
            "ntok": int(len(enc.ids)),
        })

    total_tokens_qwen = sum(p["ntok"] for p in archive)
    assert total_tokens_qwen >= 1_000_000, f"{ds_tag} 토큰 부족: {total_tokens_qwen}"

    # 분할 문항 직렬화 (G2: own_pool 금지, chain 인덱스 매핑)
    def _finalize_split(items: list[dict], include_32k_flag: bool = False):
        out = []
        for it in items:
            chain = [h2pid[h] for _, _, h in it["sup_paras"]]
            chain_h = [h for _, _, h in it["sup_paras"]]
            rec = {
                "qid": it["qid"],
                "orig_id": it["orig_id"],
                "dataset": it["dataset"],
                "qtype": it["qtype"],
                "hop": it["hop"],
                "comp": it["comp"],
                "question": it["question"],
                "answer": it["answer"],
                "aliases": it["aliases"],
                "supporting_titles": it["supporting_titles"],
                "chain": chain,
                "chain_h": chain_h,
            }
            if include_32k_flag:
                rec["in_32k_subset"] = bool(it["in_32k_subset"])
            out.append(rec)
        return out

    s_tune = _finalize_split(tune_dev)
    s_iter = _finalize_split(iter_val)
    s_hold = _finalize_split(blind_hold, include_32k_flag=True)

    # 무누수·군집·균등성 엄격 단언
    q_tune = {r["qid"] for r in s_tune}
    q_iter = {r["qid"] for r in s_iter}
    q_hold = {r["qid"] for r in s_hold}
    assert not (q_tune & q_iter) and not (q_tune & q_hold) and not (q_iter & q_hold)

    c_tune = {r["comp"] for r in s_tune}
    c_iter = {r["comp"] for r in s_iter}
    c_hold = {r["comp"] for r in s_hold}
    assert not (c_tune & c_iter) and not (c_tune & c_hold) and not (c_iter & c_hold), "분할 간 군집 교차 누수!"

    for r in s_tune + s_iter + s_hold:
        assert str(r["answer"]).strip().lower() not in ("", "yes", "no")
        for pid in r["chain"]:
            p = archive[pid]
            assert p["h"] not in mus_guard[0]
            assert s4_env.norm_text(p["title"]) not in mus_guard[1]
            assert s4_env.norm_text(p["text"]) not in mus_guard[2]

    hold_stats = _cluster_stats([r["comp"] for r in s_hold])
    assert hold_stats["G"] >= 60, f"{ds_tag} G={hold_stats['G']} < 60"
    assert hold_stats["G_eff"] >= 48.0, f"{ds_tag} G_eff={hold_stats['G_eff']} < 48.0"
    assert hold_stats["max_cluster_frac"] <= 0.10

    s_hold_32k = [r for r in s_hold if r["in_32k_subset"]]
    hold_32k_stats = _cluster_stats([r["comp"] for r in s_hold_32k])
    assert len(s_hold_32k) == 120 and hold_32k_stats["G"] >= 48

    extra_stats = {}
    if ds_tag == "2wiki":
        s_hold_4h = [r for r in s_hold if r["hop"] == 4]
        st_4h = _cluster_stats([r["comp"] for r in s_hold_4h])
        assert len(s_hold_4h) == 120 and st_4h["G"] >= 24 and st_4h["G_eff"] >= 20.0
        extra_stats["blind_holdout_4h"] = st_4h

    # 저장 (blind_holdout 은 private/ 에 물리 격리)
    arch_p = f"{s4_env.DATA_DIR}/{ds_tag}_archive_1m.json"
    tune_p = f"{s4_env.DATA_DIR}/{ds_tag}_tune_dev.json"
    iter_p = f"{s4_env.DATA_DIR}/{ds_tag}_iter_val.json"
    priv_dir = s4_env.DATA_DIR + "/private"
    os.makedirs(priv_dir, exist_ok=True)
    hold_p = f"{priv_dir}/{ds_tag}_blind_holdout.json"

    s4_env.jdump(archive, arch_p)
    s4_env.jdump(s_tune, tune_p)
    s4_env.jdump(s_iter, iter_p)
    s4_env.jdump(s_hold, hold_p)

    # 골드 위치 KS 균등성
    ks_tune = _ks_uniform_test([pid for r in s_tune for pid in r["chain"]], len(archive))
    ks_iter = _ks_uniform_test([pid for r in s_iter for pid in r["chain"]], len(archive))
    ks_hold = _ks_uniform_test([pid for r in s_hold for pid in r["chain"]], len(archive))

    return {
        "archive": {
            "path": arch_p,
            "sha256": _sha256_file(arch_p),
            "n_paras": len(archive),
            "total_tokens_qwen": int(total_tokens_qwen),
            "duplicates": 0,
            "own_pool_present": False,
        },
        "exclusions": excl,
        "musique_train16k_overlap": 0,
        "yesno_count": 0,
        "cross_split_cluster_overlap": 0,
        "splits": {
            "tune_dev": {
                "path": tune_p,
                "sha256": _sha256_file(tune_p),
                "hop_counts": dict(collections.Counter(r["hop"] for r in s_tune)),
                "ks_uniformity": ks_tune,
                **_cluster_stats([r["comp"] for r in s_tune]),
            },
            "iter_val": {
                "path": iter_p,
                "sha256": _sha256_file(iter_p),
                "hop_counts": dict(collections.Counter(r["hop"] for r in s_iter)),
                "ks_uniformity": ks_iter,
                **_cluster_stats([r["comp"] for r in s_iter]),
            },
            "blind_holdout": {
                "path": hold_p,
                "sha256": _sha256_file(hold_p),
                "hop_counts": dict(collections.Counter(r["hop"] for r in s_hold)),
                "ks_uniformity": ks_hold,
                **hold_stats,
            },
            "blind_holdout_32k_nested": {
                "hop_counts": dict(collections.Counter(r["hop"] for r in s_hold_32k)),
                **hold_32k_stats,
            },
            **extra_stats,
        },
    }


def main():
    s4_env.set_offline(True)
    tok_qwen = Tokenizer.from_file(s4_env.QWEN_DIR + "/tokenizer.json")
    t2a = build_track2a_splits()
    mus_guard = _load_musique_train16k_guard()
    w2 = build_track3_dataset("2wiki", mus_guard, tok_qwen)
    hp = build_track3_dataset("hotpot", mus_guard, tok_qwen)

    manifest = {
        "seed": s4_env.SEED,
        "track2a": t2a,
        "track3": {
            "2wiki": w2,
            "hotpot": hp,
        },
    }
    man_p = s4_env.DATA_DIR + "/SPLIT_MANIFEST_S4.json"
    s4_env.jdump(manifest, man_p)
    print("SPLIT_MANIFEST_S4 written:", man_p)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
