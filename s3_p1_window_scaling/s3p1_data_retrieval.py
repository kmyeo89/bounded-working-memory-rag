"""Sprint 3 P1 데이터·회수 계층: holdout N_120/600 적재, 1M MiniLM-MDR 깊이-4 빔 사전계산(캐시), 단일 채움 규칙, K=4 체인 슬롯.

SPRINT3_P1_SPEC.ko.md v1.1 §2.2(단일 채움 규칙 pack_unified_wm), §2.3(P1b 체인 슬롯).
S1/S2 코드·자산은 읽기 전용으로만 참조한다. holdout_eval 은 load_s3p1_ctx() 안에서만 연다(사전 승인된 최종 평가 경로).
"""
import hashlib
import os
import pickle
import sys
import time

S3P1_CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
S2_CODE_DIR = os.path.abspath(S3P1_CODE_DIR + "/../working_memory_s2").replace("\\", "/")
for _p in (S3P1_CODE_DIR, S2_CODE_DIR):
    if _p not in sys.path:
        sys.path.append(_p)
if sys.path[0] != S3P1_CODE_DIR:
    sys.path.insert(0, S3P1_CODE_DIR)

import numpy as np

import env_setup as E
import s2_data as D2
import s2_retrieval as R2

S3P1_WORK = E.D_ROOT + "/working_memory_s3_p1"
N120_HOP_COUNTS = {2: 30, 3: 50, 4: 40}  # S2 N_120 과 동일(층화 해시 salt 포함)
N120_SALT = "s2_32k_sub"
CACHE_VERSION = 1


def load_s3p1_ctx():
    """holdout_eval 600문항 컨텍스트와 S2 와 동일한 N_120 / 전체 인덱스를 반환한다.

    반환: (ctx, n120_idx, all_idx)
    """
    qs, paras, sub = D2.load_ds("hold", allow_holdout=True)
    ctx = D2.S2Ctx("hold", qs, paras, sub)
    n120_idx = D2.stratified_indices(qs, N120_HOP_COUNTS, salt=N120_SALT)
    all_idx = list(range(len(qs)))
    return ctx, n120_idx, all_idx


def _cache_key(ctx, qsel, ckpt_path):
    qids = [ctx.qs[qi]["qid"] for qi in qsel]
    h = hashlib.sha256(("|".join(qids) + "#" + ctx.ds + "#%d" % ctx.N).encode("utf8")).hexdigest()[:24]
    try:
        st = os.stat(ckpt_path)
        ck = "%d_%d" % (st.st_size, int(st.st_mtime))
    except OSError:
        ck = "nockpt"
    return "v%d|%s|%s" % (CACHE_VERSION, h, ck)


def precompute_1m_mdr(ctx, qsel, cache_path=None, device="cuda", ckpt_path=None, B=4, K_hops=4):
    """MiniLM-MDR(S1 clean 체크포인트) 1M 풀에서 오라클 H 없이 깊이 K_hops 빔 탐색 + 질문(q0) 코사인.

    반환 dict:
      chains_by_q  {qi: [(path_tuple_len_K_hops, sum_logprob), ...]}  (점수 내림차순, 최대 B개)
      q0_sim_by_qi {qi: np.float32 [N]}  질문만으로 계산한 코사인 유사도 (보충 채움용)
      ret_sec_per_q  문항당 회수 시간(초; 코퍼스 인코딩 제외)
      corpus_enc_seconds, minilm_truncation, cache_key, qids
    cache_path 가 있으면 pickle 캐시를 읽고(키 일치 시) 쓴다. 완료 후 MiniLM 은 즉시 해제한다.
    """
    ckpt_path = ckpt_path or E.S1_MINILM_CKPT
    key = _cache_key(ctx, qsel, ckpt_path)
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            if cached.get("cache_key") == key:
                cached["from_cache"] = True
                return cached
        except Exception:
            pass
    import torch
    ml, ml_cfg = R2.MiniLM.from_s1_checkpoint(ckpt_path=ckpt_path, device=device)
    try:
        t0 = time.time()
        Demb = ml.doc_matrix(ctx.paras)
        enc_sec = time.time() - t0
        scorer = R2.MiniScorer(ml, Demb, ml_cfg["tau"], ctx)
        t1 = time.time()
        chains = R2.beam_search_fixed_k4(ctx, scorer, "1m", B=B, K_hops=K_hops, qsel=list(qsel))
        q0 = scorer.q0_cosine(list(qsel))
        ret_sec = (time.time() - t1) / max(1, len(qsel))
        out = {
            "chains_by_q": {int(qi): [(tuple(int(x) for x in path), float(lp)) for path, lp in chains[qi]]
                            for qi in qsel},
            "q0_sim_by_qi": {int(qi): np.asarray(q0[r], dtype=np.float32) for r, qi in enumerate(qsel)},
            "ret_sec_per_q": float(ret_sec),
            "corpus_enc_seconds": float(enc_sec),
            "minilm_truncation": dict(ml.trunc),
            "cache_key": key,
            "qids": [ctx.qs[qi]["qid"] for qi in qsel],
            "from_cache": False,
        }
    finally:
        ml.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(out, f, protocol=4)
        os.replace(tmp, cache_path)
    return out


def _sorted_chains(chains_depth4):
    """합산 로그점수 내림차순(동점이면 경로 사전순)으로 안정 정렬한 체인 목록."""
    return sorted(((tuple(int(x) for x in p), float(lp)) for p, lp in chains_depth4), key=lambda c: (-c[1], c[0]))


def pack_unified_wm(ctx, qi, chains_depth4, q0_sim_row, budget_tokens):
    """P1a 단일 채움 규칙 (SPRINT3_P1_SPEC §2.2). 모든 W 에 동일하게 적용한다.

    1) MDR 체인을 합산 로그점수 내림차순으로, 각 체인 내부는 hop1→hop4 순으로 중복 없이 담되
       used + ntok <= W 이면 채택, 초과하면 건너뛴다(continue).
    2) 잔여 예산은 1M 후보 풀의 미선택 문단을 q0_sim 내림차순(score_desc)으로 순회하며 채운다.
       used >= W - 100 이 되면 종료하고, 다음 문단이 예산을 초과할 때 used >= int(W*0.94) 이면 종료한다.
    3) 프롬프트 내 배치 순서는 채택 순서를 그대로 유지한다.
    반환: (선택된 풀 색인 목록, 선택 문단 토큰 합).
    """
    W = int(budget_tokens)
    ntok = ctx.ntok
    selected, seen, used = [], set(), 0
    for path, _lp in _sorted_chains(chains_depth4):
        for p in path:
            if p in seen:
                continue
            nt = int(ntok[p])
            if used + nt > W:
                continue
            seen.add(p)
            selected.append(int(p))
            used += nt
    if used < W - 100:
        row = np.asarray(q0_sim_row, dtype=np.float64)
        valid = ctx.cand["1m"][qi]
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


def build_chain_slots(ctx, qi, chains_depth4, K=4):
    """P1b: 합산 점수 상위 K개 빔 체인을 각각 독립 작업기억 슬롯(hop1→hop4 순)으로 변환.

    슬롯: dict(chain_rank(0=최고), beam_logprob, pool_idxs, blocks=[(pid,title,text)], passage_tokens)
    blocks 와 pool_idxs 는 같은 순서로 정렬되어 있다(pid → 풀 색인 매핑에 그대로 사용).
    """
    slots = []
    for rank, (path, lp) in enumerate(_sorted_chains(chains_depth4)[:K]):
        pool_idxs = []
        for p in path:
            if p not in pool_idxs:
                pool_idxs.append(int(p))
        blocks = []
        for k, pi in enumerate(pool_idxs):
            para = ctx.paras[pi]
            blocks.append(("P%04d" % (k + 1), para["title"], para["text"]))
        slots.append({
            "chain_rank": int(rank),
            "beam_logprob": float(lp),
            "pool_idxs": pool_idxs,
            "blocks": blocks,
            "passage_tokens": int(sum(int(ctx.ntok[p]) for p in pool_idxs)),
        })
    return slots
