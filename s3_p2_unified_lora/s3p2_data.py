"""Sprint 3 Phase 2 무누출 16,611 학습풀, 브리지 인지 BM25 하드 네거티브, 3종 공유 1:1:1 배치 스케줄,
평가 컨텍스트 및 접미사 보존 토크나이징 (SPRINT3_P2_SPEC.ko.md §2, §3.3, §5).

독립 구현: S1/S2 모듈을 임포트하지 않아 env_setup 충돌이 없으며, 기존 S1/S2/S3P1 자산은 읽기 전용으로만 참조한다.
"""
import collections
import hashlib
import math
import os
import re
import time

import numpy as np

import env_setup as E

MAX_STEPS = 1500
BS_SCHEDULE = 64
HOP_BATCH_COUNTS = {2: 21, 3: 22, 4: 21}  # 합 64 (≈ 1:1:1)
N120_HOP_COUNTS = {2: 30, 3: 50, 4: 40}
N30_HOP_COUNTS = {2: 10, 3: 10, 4: 10}
N120_SALT = "s2_32k_sub"
EXPECTED_HOLDOUT_DIGEST = "f3f9da650611e77632cb73aa"

PASSAGE_SUFFIX = "\nThis passage is about:"
QUERY_SUFFIX = "\nNext missing fact is about:"

EXTRACT_TMPL = (
    "<|im_start|>user\nQuestion: {q}\n\nPassage:\n{title}\n{text}\n\n"
    "State, in at most a few words, the key fact or entity from this passage that is needed as an "
    "intermediate step to answer the question. Reply with only that short phrase.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of in on at to for from by with and or but is are was were be been being as that this
these those it its which who whom whose what when where why how not no do does did has have had he she they them
his her their we you i me my our your than then so such also into over under after before about between during
""".split())


def tokenize_bm25(text):
    return [t for t in _TOKEN_RE.findall(str(text).lower()) if t not in STOPWORDS]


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
            for t, c in collections.Counter(toks).items():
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

    def topk_masked(self, query, k, blocked_mask, extra_exclude=()):
        """blocked_mask: bool[N] (True=제외). extra_exclude: 추가 제외 색인 목록."""
        s = self.score(query)
        s[blocked_mask] = -1e9
        if extra_exclude:
            s[np.asarray(list(extra_exclude), dtype=np.int64)] = -1e9
        k = min(int(k), self.n)
        idx = np.argpartition(-s, k - 1)[:k]
        return idx[np.lexsort((idx, -s[idx]))]


# ------------------------------ 프롬프트 & 접미사 보존 토크나이징 ------------------------------
def passage_body(title, text):
    return str(title) + "\n" + str(text)


def passage_prompt(title, text):
    return passage_body(title, text) + PASSAGE_SUFFIX


def query_body(question, evidence=()):
    s = "Question: " + str(question)
    for i, (t, x) in enumerate(evidence):
        s += "\nEvidence %d: %s\n%s" % (i + 1, t, x)
    return s


def query_prompt(question, evidence=()):
    return query_body(question, evidence) + QUERY_SUFFIX


def tb_body(question, answers=()):
    s = "Question: " + str(question)
    if answers:
        s += "\nKnown: " + "; ".join(str(a).strip() for a in answers)
    return s


def tb_prompt(question, answers=()):
    return tb_body(question, answers) + QUERY_SUFFIX


def extract_prompt(question, title, text):
    return EXTRACT_TMPL.format(q=question, title=title, text=text)


def clean_extraction(s):
    s = str(s).strip().split("\n")[0].strip().strip('"').strip()
    return s[:120]


def _encode_no_special(tok, texts):
    """HF AutoTokenizer / tokenizers.Tokenizer 양쪽 호환 무특수토큰 배치 인코딩."""
    if hasattr(tok, "encode_batch"):
        return [list(e.ids) for e in tok.encode_batch(texts)]
    return [list(x) for x in tok(texts, add_special_tokens=False, truncation=False)["input_ids"]]


def tokenize_suffix_preserving(tok, bodies, suffix_str, max_len):
    """단일 문단용 PromptEOL 접미사 보존 토크나이징 (SPEC §3.3).

    본문 ID와 접미사 ID를 분리 토크나이징하여 전체 길이가 max_len 을 넘으면 본문 끝부분만 절단하고
    접미사 ID를 항상 맨 뒤에 재결합한다(len <= max_len 보장).
    반환: (id_lists, truncated_count).
    """
    max_len = int(max_len)
    suf_ids = _encode_no_special(tok, [suffix_str])[0]
    assert len(suf_ids) < max_len, "max_len(%d) 이 접미사 길이(%d)보다 커야 한다" % (max_len, len(suf_ids))
    budget = max_len - len(suf_ids)
    body_ids_list = _encode_no_special(tok, list(bodies))
    out = []
    trunc = 0
    for bids in body_ids_list:
        if len(bids) > budget:
            bids = bids[:budget]
            trunc += 1
        out.append(bids + suf_ids)
    return out, trunc


def encode_passages_tok(tok, items, max_len=384):
    """items: [(title, text)] 또는 dict{title,text} 목록 -> dict(input_ids, lengths, truncated, suffix_ids).
    S1 qwen_encoder.py 포맷(title + '\\n' + text + '\\nThis passage is about:') 유지."""
    bodies = [
        passage_body(it["title"], it["text"]) if isinstance(it, dict) else passage_body(it[0], it[1])
        for it in items
    ]
    suf_ids = _encode_no_special(tok, [PASSAGE_SUFFIX])[0]
    ids_list, trunc = tokenize_suffix_preserving(tok, bodies, PASSAGE_SUFFIX, max_len)
    return {
        "input_ids": ids_list,
        "lengths": [len(x) for x in ids_list],
        "truncated": trunc,
        "qwen_passage_truncation": {"passages": len(ids_list), "truncated": trunc},
        "suffix_ids": suf_ids,
    }


def encode_rbs_queries_tok(tok, items, max_len=1024):
    """다단계 RbS 질의 접미사·최근 증거 우선 보존 토크나이징 (SPEC §3.3 패치 1).

    items: [(question, [(title, text), ...])] (증거는 hop1 -> hop(k-1) 시간순).
    S1 qwen_encoder.py 원문 포맷('Question: ...\\nEvidence i: title\\ntext\\nNext missing fact is about:') 유지.
    max_len 초과 시: 'Question: {q}' 머리말 + 최근 증거(Evidence k-1 역순 우선) + 접미사를 보존하고
    오래된 앞쪽 증거(Evidence 1 쪽)부터 탈락/절단한다.
    """
    max_len = int(max_len)
    suf_ids = _encode_no_special(tok, [QUERY_SUFFIX])[0]
    assert len(suf_ids) < max_len
    budget_total = max_len - len(suf_ids)

    headers = ["Question: " + str(q) for q, _ in items]
    hdr_ids_list = _encode_no_special(tok, headers)

    # 전체 증거 블록을 한 번에 배치 토크나이징하여 고속 처리
    ev_texts = []
    ev_spans = []
    for _q, ev in items:
        s0 = len(ev_texts)
        for i, (t, x) in enumerate(ev):
            ev_texts.append("\nEvidence %d: %s\n%s" % (i + 1, t, x))
        ev_spans.append((s0, len(ev_texts)))
    ev_ids_all = _encode_no_special(tok, ev_texts) if ev_texts else []

    out = []
    trunc = 0
    for idx, (h_ids, (s0, s1)) in enumerate(zip(hdr_ids_list, ev_spans)):
        blocks = ev_ids_all[s0:s1]
        total_len = len(h_ids) + sum(len(b) for b in blocks)
        if total_len <= budget_total:
            seq = list(h_ids)
            for b in blocks:
                seq.extend(b)
            out.append(seq + suf_ids)
            continue

        trunc += 1
        # 머리말이 예산의 절반을 넘지 않게 하되 기본적으로 질문 전체 보존
        if len(h_ids) >= budget_total:
            seq = list(h_ids[:budget_total])
            out.append(seq + suf_ids)
            continue

        rem = budget_total - len(h_ids)
        kept_rev = []
        for b in reversed(blocks):
            if len(b) <= rem:
                kept_rev.append(b)
                rem -= len(b)
            else:
                if not kept_rev and rem > 0:
                    # 직전 브리지 증거(Evidence k-1) 단 하나가 rem 을 넘으면 가능한 앞부분을 보존
                    kept_rev.append(b[:rem])
                    rem = 0
                break
        kept = list(reversed(kept_rev))
        seq = list(h_ids)
        for b in kept:
            seq.extend(b)
        out.append(seq + suf_ids)

    return {
        "input_ids": out,
        "lengths": [len(x) for x in out],
        "truncated": trunc,
        "qwen_query_truncation": {"queries": len(out), "truncated": trunc},
        "suffix_ids": suf_ids,
    }


def encode_tb_queries_tok(tok, items, max_len=256):
    """다단계 TB 질의 접미사·최근 답 우선 보존 토크나이징 (SPEC §3.3 패치 1).

    items: [(question, [ans_str, ...])].
    max_len 초과 시: 'Question: {q}' 머리말 + 최근 홉 답(역순 우선) + 접미사를 보존한다.
    """
    max_len = int(max_len)
    suf_ids = _encode_no_special(tok, [QUERY_SUFFIX])[0]
    assert len(suf_ids) < max_len
    budget_total = max_len - len(suf_ids)

    full_bodies = [tb_body(q, ans) for q, ans in items]
    full_ids_list = _encode_no_special(tok, full_bodies)
    out = []
    trunc = 0
    for (q, ans), f_ids in zip(items, full_ids_list):
        if len(f_ids) <= budget_total:
            out.append(f_ids + suf_ids)
            continue
        trunc += 1
        h_ids = _encode_no_special(tok, ["Question: " + str(q)])[0]
        if (not ans) or len(h_ids) >= budget_total:
            out.append(h_ids[:budget_total] + suf_ids)
            continue
        # 최근 답부터 역순으로 채우고 시간순 복원
        pref_ids = _encode_no_special(tok, ["\nKnown: "])[0]
        sep_ids = _encode_no_special(tok, ["; "])[0]
        rem = budget_total - len(h_ids) - len(pref_ids)
        if rem <= 0:
            out.append(h_ids[:budget_total] + suf_ids)
            continue
        ans_ids = _encode_no_special(tok, [str(a).strip() for a in ans])
        kept_rev = []
        for a_id in reversed(ans_ids):
            need = len(a_id) + (len(sep_ids) if kept_rev else 0)
            if need <= rem:
                kept_rev.append(a_id)
                rem -= need
            else:
                if not kept_rev and rem > 0:
                    kept_rev.append(a_id[:rem])
                    rem = 0
                break
        seq = list(h_ids) + list(pref_ids)
        for j, a_id in enumerate(reversed(kept_rev)):
            if j > 0:
                seq.extend(sep_ids)
            seq.extend(a_id)
        out.append(seq[:budget_total] + suf_ids)

    return {
        "input_ids": out,
        "lengths": [len(x) for x in out],
        "truncated": trunc,
        "qwen_query_truncation": {"queries": len(out), "truncated": trunc},
        "suffix_ids": suf_ids,
    }


def split_prefix_encode(tok, mode, items, max_len=None):
    """mode in {'passage', 'rbs', 'tb'} 통합 디스패처 (SPEC §5)."""
    if mode == "passage":
        return encode_passages_tok(tok, items, max_len=384 if max_len is None else max_len)
    if mode == "rbs":
        return encode_rbs_queries_tok(tok, items, max_len=1024 if max_len is None else max_len)
    if mode == "tb":
        return encode_tb_queries_tok(tok, items, max_len=256 if max_len is None else max_len)
    raise ValueError("지원하지 않는 인코딩 모드: " + str(mode))


# ------------------------------ 전이·층화·단일 채움 유틸 ------------------------------
def transitions(questions):
    return [(qi, k) for qi, q in enumerate(questions) for k in range(1, q["hop"] + 1)]


def gold_evidence(q, k):
    out = []
    for j in range(k - 1):
        p = q["paras"][q["chain"][j]]
        out.append((p["title"], p["text"]))
    return out


def gold_answers(q, k):
    return [q["steps"][j]["a"] for j in range(k - 1)]


def stratified_indices(qs, hop_counts, salt=N120_SALT):
    chosen = set()
    for h, cnt in sorted(hop_counts.items()):
        cands = [i for i, q in enumerate(qs) if q["hop"] == h]
        cands.sort(key=lambda i: hashlib.sha256((qs[i]["qid"] + salt).encode("utf8")).hexdigest())
        if len(cands) < cnt:
            raise ValueError("%d홉 문항 수 부족: 필요 %d, 보유 %d" % (h, cnt, len(cands)))
        chosen.update(cands[:cnt])
    return [i for i in range(len(qs)) if i in chosen]


def select_smoke_3(qs):
    return stratified_indices(qs, {2: 1, 3: 1, 4: 1}, salt="s2_smoke_3")


def _sorted_chains(chains_depth4):
    return sorted(((tuple(int(x) for x in p), float(lp)) for p, lp in chains_depth4),
                  key=lambda c: (-c[1], c[0]))


def pack_unified_wm(ctx, qi, chains_depth4, q0_sim_row, budget_tokens, scale="1m"):
    """P1a/P2 단일 채움 규칙 (SPRINT3_P1_SPEC §2.2, s3p1_data_retrieval.pack_unified_wm 과 100% 동일).

    1) MDR/LoRA 체인 합산 로그점수 내림차순 → 체인 내부 hop1→hop4 순 중복 없이 추가(초과 시 continue).
    2) 잔여 예산은 해당 규모(기본 '1m') 후보 풀의 미선택 문단을 q0_sim 내림차순으로 보충
       (used >= W-100 종료, 초과 시 used >= int(W*0.94) 종료).
    반환: (선택 풀 색인 목록, 선택 문단 토큰 합).
    """
    W = int(budget_tokens)
    ntok = ctx.ntok
    valid = ctx.cand[scale][qi]
    selected, seen, used = [], set(), 0
    for path, _lp in _sorted_chains(chains_depth4):
        for p in path:
            if p in seen or not valid[p]:
                continue
            nt = int(ntok[p])
            if used + nt > W:
                continue
            seen.add(p)
            selected.append(int(p))
            used += nt
    if used < W - 100:
        row = np.asarray(q0_sim_row, dtype=np.float64)
        order = np.argsort(-np.where(valid, row, -np.inf), kind="mergesort")
        stop_hi = int(W * 0.94)
        for p in order:
            p = int(p)
            if not valid[p]:
                break
            if p in seen:
                continue
            nt = int(ntok[p])
            if used + nt > W:
                if used >= stop_hi:
                    break
                continue
            seen.add(p)
            selected.append(p)
            used += nt
            if used >= W - 100:
                break
    return selected, int(used)


# ------------------------------ 연결성분 재구성 (S1 split_data.py 비트 동일) ------------------------------
def _build_components(rows):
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


def _assign_eval(cands, hop_of, targets, rng_seed, taken, size_cap):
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


def _subsample_rows(chosen, comp_members, hop_of, targets, seed):
    rng = np.random.RandomState(seed)
    out = []
    for h in (2, 3, 4):
        pool = sorted(i for c in chosen[h] for i in comp_members[c] if hop_of[i] == h)
        pick = rng.choice(len(pool), size=targets[h], replace=False)
        out += [pool[j] for j in sorted(pick)]
    return sorted(out)


def _make_question(d, comp_id):
    paras = [
        {"idx": p["idx"], "title": p["title"], "text": p["paragraph_text"],
         "h": E.para_hash(p["title"], p["paragraph_text"]), "sup": bool(p["is_supporting"])}
        for p in d["paragraphs"]
    ]
    chain = E.hop_chain(d)
    return {
        "qid": d["id"], "hop": len(chain), "question": d["question"], "answer": d["answer"],
        "aliases": d.get("answer_aliases", []), "comp": "C%d" % comp_id, "paras": paras,
        "chain": chain, "chain_h": [paras[i]["h"] for i in chain],
        "steps": [{"q": s["question"], "a": s["answer"], "idx": s["paragraph_support_idx"]}
                  for s in d["question_decomposition"]],
    }


def _data_paths():
    return {
        "train_q": E.DATA_DIR + "/train_q_16k.json",
        "corpus": E.DATA_DIR + "/train_corpus_16k.json",
        "neg": E.DATA_DIR + "/train_negatives_16k.npz",
        "sched": E.DATA_DIR + "/train_schedule_16k.npz",
        "manifest": E.DATA_DIR + "/DATA_MANIFEST_16K.json",
    }


def build_all_data(force=False):
    """전체 16,611 무누출 학습풀 + 브리지 인지 BM25 네거티브 + 1:1:1 공유 스케줄 구축 (SPEC §2).

    이미 구축되었고 SHA-256 봉인이 일치하면(force=False) 즉시 매니페스트를 반환한다.
    """
    paths = _data_paths()
    if (not force) and all(os.path.exists(p) for p in paths.values()):
        man = E.jload(paths["manifest"])
        files_ok = all(E.sha256_file(paths[k]) == man["files"][k] for k in ("train_q", "corpus", "neg", "sched"))
        if files_ok:
            E.log("16K 학습 데이터 캐시 일치 확인 (재구축 생략)", "data")
            return man

    t0 = time.time()
    E.log("build_all_data 시작 (16,611 학습풀 재구성)", "data")
    rows = E.load_rows()
    hop_of = [len(d["question_decomposition"]) for d in rows]
    comp_of, comps, row_keys = _build_components(rows)
    id2i = {d["id"]: i for i, d in enumerate(rows)}
    demo_comps_all = {comp_of[id2i[x]] for x in E.DEMO_IDS}
    giant = max(comps, key=lambda c: len(comps[c]))
    demo_in_giant = sorted(id2i[x] for x in E.DEMO_IDS if comp_of[id2i[x]] == giant)
    demo_comps = demo_comps_all - {giant}
    excluded_rows = sorted(set(i for c in demo_comps for i in comps[c]) | set(demo_in_giant))
    cands = sorted([(c, m) for c, m in comps.items() if c != giant and c not in demo_comps], key=lambda x: x[0])

    hold_t = {2: 200, 3: 250, 4: 150}
    probe_t = {2: 100, 3: 120, 4: 80}
    ok = False
    for attempt in range(500):
        cap = (40, 100, 400, 100000)[min(3, attempt // 50)]
        taken = set()
        ok1, hold_c, _ = _assign_eval(cands, hop_of, hold_t, E.SEED + attempt, taken, cap)
        ok2, probe_c, _ = _assign_eval(cands, hop_of, probe_t, E.SEED + 100003 + attempt, taken, cap)
        if ok1 and ok2:
            ok = True
            break
    assert ok, "S1 연결성분 배정 재현 실패"

    comp_members = dict(comps)
    hold_rows = _subsample_rows(hold_c, comp_members, hop_of, hold_t, E.SEED + 31)
    probe_rows = _subsample_rows(probe_c, comp_members, hop_of, probe_t, E.SEED + 37)
    all_hold = [c for h in hold_c for c in hold_c[h]]
    all_probe = [c for h in probe_c for c in probe_c[h]]
    eval_comp_rows = {i for c in all_hold + all_probe for i in comp_members[c]}
    eval_set = set(hold_rows) | set(probe_rows)
    excl_set = set(excluded_rows)
    train_rows = [i for i in range(len(rows)) if i not in eval_comp_rows and i not in excl_set]

    # S1 SPLIT_MANIFEST.json 과 일치 단언 (holdout 원문 미열람)
    s1_man = E.jload(E.S1_SPLITS + "/SPLIT_MANIFEST.json")
    probe_q_s1 = E.jload(E.S1_SPLITS + "/probe_dev.json")
    probe_qids_re = [rows[i]["id"] for i in probe_rows]
    assert probe_qids_re == [q["qid"] for q in probe_q_s1], "재구성 probe_dev qid 불일치"

    hold_sup_hashes = set()
    for i in hold_rows:
        for p in rows[i]["paragraphs"]:
            if p["is_supporting"]:
                hold_sup_hashes.add(E.para_hash(p["title"], p["paragraph_text"]))
    hold_digest = E.text_hash(" ".join(sorted(hold_sup_hashes)))
    assert hold_digest == EXPECTED_HOLDOUT_DIGEST, "holdout digest 불일치: " + hold_digest
    assert hold_digest == s1_man["holdout_eval"]["support_hash_digest"], "S1 manifest digest 불일치"

    def keyset(idx):
        s = set()
        for i in idx:
            s.update(row_keys[i])
        return s

    kh, kp, kt = keyset(hold_rows), keyset(probe_rows), keyset(train_rows)
    key_overlap = {"holdout&probe": len(kh & kp), "holdout&train": len(kh & kt), "probe&train": len(kp & kt)}
    comp_overlap = {
        "holdout&probe": len({comp_of[i] for i in hold_rows} & {comp_of[i] for i in probe_rows}),
        "holdout&train": len({comp_of[i] for i in hold_rows} & {comp_of[i] for i in train_rows}),
        "probe&train": len({comp_of[i] for i in probe_rows} & {comp_of[i] for i in train_rows}),
    }
    assert not any(key_overlap.values()), "연결 키 누출: %s" % key_overlap
    assert not any(comp_overlap.values()), "연결 성분 누출: %s" % comp_overlap

    # 전체 문단 해시 / 보호 지지 해시 / 평가 풀 해시 / 패딩 예비 (S1 split_data.py 동일)
    all_hashes = set()
    support_all = set()
    row_para_hashes = []
    for d in rows:
        hs = []
        for p in d["paragraphs"]:
            h = E.para_hash(p["title"], p["paragraph_text"])
            hs.append(h)
            all_hashes.add(h)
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
    protected_s1 = set(E.jload(E.S1_SPLITS + "/protected_support_hashes.json"))
    assert protected == protected_s1 and len(protected) == 932, "protected 지지 해시 불일치"
    reserve = {h for h in all_hashes if h not in support_all and h not in eval_pool_hashes and int(h, 16) % 2 == 0}
    neg_block = protected | eval_pool_hashes | reserve

    # 16,611 학습 문항 및 코퍼스
    train_q = [_make_question(rows[i], comp_of[i]) for i in train_rows]
    by_hop = dict(collections.Counter(q["hop"] for q in train_q))
    assert len(train_q) == 16611, "train_q 수 불일치: %d" % len(train_q)
    assert by_hop == {2: 12496, 3: 3190, 4: 925}, "train_q 홉 분포 불일치: %s" % by_hop

    corp_map = {}
    for q in train_q:
        for p in q["paras"]:
            corp_map.setdefault(p["h"], {"h": p["h"], "title": p["title"], "text": p["text"]})
    corpus = []
    for h, v in corp_map.items():
        v["neg_ok"] = (h not in neg_block)
        corpus.append(v)
    corpus.sort(key=lambda v: v["h"])
    h2i = {v["h"]: idx for idx, v in enumerate(corpus)}
    for q in train_q:
        q["own_pool"] = [h2i[p["h"]] for p in q["paras"]]
        q["chain_pool"] = [h2i[h] for h in q["chain_h"]]

    train_sup = {h for q in train_q for h in q["chain_h"]}
    assert not (train_sup & protected), "학습 지지 문단과 평가 지지 문단 겹침"
    assert sum(1 for v in corpus if v["neg_ok"] and v["h"] in protected) == 0
    assert sum(1 for v in corpus if v["neg_ok"] and v["h"] in reserve) == 0

    trs = transitions(train_q)
    T = len(trs)
    assert T == 38262, "전이 수 불일치: %d" % T
    E.log("16K 코퍼스 %d문단(neg_ok %d), 전이 %d — 브리지 인지 BM25 구축 시작" % (
        len(corpus), sum(1 for v in corpus if v["neg_ok"]), T), "data")

    # 브리지 인지 BM25 하드 네거티브 (SPEC §2.2)
    t_bm = time.time()
    bm = BM25([p["title"] + "\n" + p["text"] for p in corpus])
    neg_ok_arr = np.asarray([bool(p["neg_ok"]) for p in corpus], dtype=bool)
    blocked = ~neg_ok_arr
    rs_neg = np.random.RandomState(E.SEED)

    pos = np.zeros(T, dtype=np.int32)
    chain = -np.ones((T, 4), dtype=np.int32)
    own_pad = -np.ones((T, 8), dtype=np.int32)
    own_cnt = np.zeros(T, dtype=np.int32)
    bm_pad = np.zeros((T, 16), dtype=np.int32)
    k_hop = np.zeros(T, dtype=np.int32)
    q_hop = np.zeros(T, dtype=np.int32)
    qi_arr = np.zeros(T, dtype=np.int32)

    q_top32_cache = {}
    for t, (qi, k) in enumerate(trs):
        q = train_q[qi]
        cp = q["chain_pool"]
        pos[t] = cp[k - 1]
        chain[t, :len(cp)] = cp
        k_hop[t] = k
        q_hop[t] = q["hop"]
        qi_arr[t] = qi

        own = [i for i, p in zip(q["own_pool"], q["paras"]) if (not p["sup"]) and neg_ok_arr[i]]
        own = list(dict.fromkeys(own))
        rs_neg.shuffle(own)
        own = own[:8]
        own_pad[t, :len(own)] = own
        own_cnt[t] = len(own)

        if qi not in q_top32_cache:
            q_top32_cache[qi] = bm.topk_masked(q["question"], 32, blocked, extra_exclude=cp)
        q_top = q_top32_cache[qi]
        if k == 1:
            sel = q_top[:16].tolist()
        else:
            prev_ans = q["steps"][k - 2]["a"]
            b_top = bm.topk_masked(q["question"] + " " + prev_ans, 16, blocked, extra_exclude=cp)
            sel = []
            seen = set()
            for x in q_top[:8]:
                xi = int(x)
                if xi not in seen:
                    seen.add(xi)
                    sel.append(xi)
            for x in b_top[:8]:
                xi = int(x)
                if xi not in seen:
                    seen.add(xi)
                    sel.append(xi)
            for x in q_top:
                if len(sel) >= 16:
                    break
                xi = int(x)
                if xi not in seen:
                    seen.add(xi)
                    sel.append(xi)
        assert len(sel) == 16, "BM25 네거티브 16개 미달"
        bm_pad[t] = sel
        if (t + 1) % 10000 == 0:
            E.log("BM25 하드 네거티브 진행 %d/%d (%.1fs)" % (t + 1, T, time.time() - t_bm), "data")

    used_neg = set(own_pad[own_pad >= 0].tolist()) | set(bm_pad.ravel().tolist())
    non_neg_ok_exposure = int(sum(1 for i in used_neg if not neg_ok_arr[i]))
    assert non_neg_ok_exposure == 0, "비허용 네거티브 노출: %d" % non_neg_ok_exposure
    # 체인 문단(정답 포함)이 own_pad 또는 bm_pad에 0건임을 전수 검증
    chain_in_neg = 0
    for t in range(T):
        cset = set(int(x) for x in chain[t] if x >= 0)
        for x in own_pad[t, :own_cnt[t]]:
            if int(x) in cset:
                chain_in_neg += 1
        for x in bm_pad[t]:
            if int(x) in cset:
                chain_in_neg += 1
    assert chain_in_neg == 0, "하드 네거티브 내 정답/체인 문단 혼입: %d" % chain_in_neg
    E.log("브리지 인지 BM25 네거티브 완료 (%.1fs), 사용 고유 문단 %d, 비허용 노출 0" % (
        time.time() - t_bm, len(used_neg)), "data")

    # 3종 공정 공유 1:1:1 홉 균형 배치 스케줄 (SPEC §2.3)
    rs_sc = np.random.RandomState(E.SEED + 101)
    streams = {}
    for h in (2, 3, 4):
        idx_h = np.where(q_hop == h)[0].astype(np.int32)
        streams[h] = [idx_h, np.empty(0, dtype=np.int32), 0]

    def draw_hop(h, cnt):
        base, buf, ptr = streams[h]
        out = []
        while len(out) < cnt:
            if ptr >= len(buf):
                buf = base[rs_sc.permutation(len(base))]
                ptr = 0
            take = min(cnt - len(out), len(buf) - ptr)
            out.extend(buf[ptr:ptr + take].tolist())
            ptr += take
        streams[h] = [base, buf, ptr]
        return out

    batch_t_idx = np.zeros((MAX_STEPS, BS_SCHEDULE), dtype=np.int32)
    batch_neg_idx = np.zeros((MAX_STEPS, BS_SCHEDULE, 2), dtype=np.int32)
    for step in range(MAX_STEPS):
        row_t = draw_hop(2, HOP_BATCH_COUNTS[2]) + draw_hop(3, HOP_BATCH_COUNTS[3]) + draw_hop(4, HOP_BATCH_COUNTS[4])
        row_t = np.asarray(row_t, dtype=np.int32)
        rs_sc.shuffle(row_t)
        batch_t_idx[step] = row_t
        for b, t in enumerate(row_t):
            oc = int(own_cnt[t])
            if oc > 0:
                n0 = int(own_pad[t, rs_sc.randint(oc)])
            else:
                n0 = int(bm_pad[t, rs_sc.randint(16)])
            n1 = int(bm_pad[t, rs_sc.randint(16)])
            if n1 == n0:
                for cand_i in bm_pad[t]:
                    if int(cand_i) != n0:
                        n1 = int(cand_i)
                        break
            batch_neg_idx[step, b, 0] = n0
            batch_neg_idx[step, b, 1] = n1

    # 스케줄 단언 검증
    for step in range(MAX_STEPS):
        hs = q_hop[batch_t_idx[step]]
        assert int((hs == 2).sum()) == 21 and int((hs == 3).sum()) == 22 and int((hs == 4).sum()) == 21
    assert bool(neg_ok_arr[batch_neg_idx].all()), "스케줄 네거티브에 비허용 문단 포함"

    E.jdump(train_q, paths["train_q"])
    E.jdump(corpus, paths["corpus"])
    np.savez_compressed(
        paths["neg"],
        pos=pos, chain=chain, own_pad=own_pad, own_cnt=own_cnt, bm_pad=bm_pad,
        k_hop=k_hop, q_hop=q_hop, qi=qi_arr,
    )
    np.savez_compressed(
        paths["sched"],
        batch_t_idx=batch_t_idx, batch_neg_idx=batch_neg_idx,
        hop_counts_per_step=np.asarray([21, 22, 21], dtype=np.int32),
        seed=np.int64(E.SEED),
    )

    manifest = {
        "seed": E.SEED,
        "train_questions": len(train_q),
        "train_by_hop": {str(h): by_hop[h] for h in (2, 3, 4)},
        "train_transitions": T,
        "train_transitions_by_qhop": {str(h): int((q_hop == h).sum()) for h in (2, 3, 4)},
        "train_transitions_by_khop": {str(k): int((k_hop == k).sum()) for k in (1, 2, 3, 4)},
        "corpus_paragraphs": len(corpus),
        "corpus_neg_ok": int(neg_ok_arr.sum()),
        "used_negative_paragraphs": len(used_neg),
        "schedule": {"max_steps": MAX_STEPS, "bs": BS_SCHEDULE, "hop_counts": [21, 22, 21]},
        "leak_checks": {
            "s1_probe_qids_exact_match": True,
            "s1_holdout_support_hash_digest": hold_digest,
            "s1_holdout_digest_match": True,
            "connection_key_overlap": key_overlap,
            "component_overlap": comp_overlap,
            "protected_support_hashes": len(protected),
            "train_sup_in_protected": 0,
            "non_neg_ok_exposure": non_neg_ok_exposure,
            "chain_in_hard_negatives": chain_in_neg,
        },
        "build_seconds": round(time.time() - t0, 2),
        "files": {k: E.sha256_file(paths[k]) for k in ("train_q", "corpus", "neg", "sched")},
    }
    E.jdump(manifest, paths["manifest"])
    E.log("build_all_data 완료 (%.1fs): %s" % (time.time() - t0, manifest["leak_checks"]), "data")
    return manifest


# ------------------------------ 적재기 & 평가 컨텍스트 ------------------------------
def load_negatives_16k():
    paths = _data_paths()
    z = np.load(paths["neg"])
    return {k: z[k] for k in z.files}


def load_schedule_16k():
    paths = _data_paths()
    z = np.load(paths["sched"])
    return {k: z[k] for k in z.files}


def load_train_16k():
    """반환 dict: qs (16,611), corpus (~76K), trs (38,262), neg (dict of numpy arrays)."""
    paths = _data_paths()
    qs = E.jload(paths["train_q"])
    corpus = E.jload(paths["corpus"])
    trs = transitions(qs)
    neg = load_negatives_16k()
    return {"qs": qs, "corpus": corpus, "trs": trs, "neg": neg}


class EvalCtx:
    """S2Ctx + S1 Ctx 통합 호환 평가 컨텍스트 (probe_dev / holdout_eval)."""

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

        self.trs = transitions(qs)
        self.T = len(self.trs)
        self.tf_index = {t: i for i, t in enumerate(self.trs)}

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

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25([p["title"] + "\n" + p["text"] for p in self.paras])
        return self._bm25

    def stratified_n120(self):
        return stratified_indices(self.qs, N120_HOP_COUNTS, salt=N120_SALT)

    def stratified_n30(self):
        return stratified_indices(self.qs, N30_HOP_COUNTS, salt=N120_SALT)

    def subpool_32k_indices(self, qi):
        own = self.sub["own"][qi]
        own = [int(x) for x in own[own >= 0]]
        n32 = int(self.sub["n32"][qi])
        pr = [int(x) for x in self.sub["perm"][qi, :n32]]
        idxs = list(dict.fromkeys(own + pr))
        qid = self.qs[qi]["qid"]
        idxs.sort(key=lambda pi: hashlib.sha256((qid + self.paras[pi]["h"]).encode("utf8")).hexdigest())
        return idxs


def load_eval_ctx(ds, allow_holdout=False):
    """ds in {'probe', 'hold'}. holdout_eval 은 allow_holdout=True(--stage final/latency)일 때만 허용."""
    if ds == "probe":
        qs = E.jload(E.S1_SPLITS + "/probe_dev.json")
        pool = E.jload(E.S1_SPLITS + "/probe_dev_pool.json")
        sub = dict(np.load(E.S1_SPLITS + "/probe_dev_subpool.npz"))
    elif ds == "hold":
        if not allow_holdout:
            raise PermissionError("튜닝/개발 중에는 holdout_eval 열람이 금지된다 (allow_holdout=True 필요)")
        qs = E.jload(E.S1_PRIVATE + "/holdout_eval.json")
        pool = E.jload(E.S1_PRIVATE + "/holdout_eval_pool.json")
        sub = dict(np.load(E.S1_PRIVATE + "/holdout_eval_subpool.npz"))
    else:
        raise ValueError("지원하지 않는 ds: " + str(ds))
    paras = pool if isinstance(pool, list) else pool["paragraphs"]
    return EvalCtx(ds, qs, paras, sub)


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    man = build_all_data(force=args.force)
    print(json.dumps(man, ensure_ascii=False, indent=1))
