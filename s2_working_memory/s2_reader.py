"""Sprint 2 공통 판독기(Qwen3-4B-Instruct-2507 BF16, do_sample=False) 및 전 조건 실행기."""
import time

import numpy as np
import torch

import env_setup as E
import s2_metrics as M
import s2_retrieval as R
import s2_wm as W


class QwenReader:
    """Qwen3-4B-Instruct-2507 상주 단일 적재 판독기 (BF16, sdpa, use_gqa_in_sdpa=False, do_sample=False)."""

    def __init__(self, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda attention_mask, key: False
        self.tok = AutoTokenizer.from_pretrained(E.QWEN_DIR)
        self.tok.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(
            E.QWEN_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        self.model.eval()
        self.device = device

    def close(self):
        del self.model
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=8, max_tokens_batch=12000):
        """left-padding 결정적 생성(do_sample=False).

        반환: (texts, prompt_tokens_list, per_item_seconds_list).
        """
        if not prompts:
            return [], [], []
        self.tok.padding_side = "left"
        try:
            n = len(prompts)
            enc = self.tok(prompts, add_special_tokens=False)["input_ids"]
            ptoks = [len(x) for x in enc]
            order = sorted(range(n), key=lambda i: ptoks[i])
            outs = [None] * n
            secs = [0.0] * n
            i = 0
            while i < n:
                j = i
                maxlen = 0
                while j < n and (j - i) < max_bs:
                    ml = max(maxlen, ptoks[order[j]])
                    if ml * (j - i + 1) > max_tokens_batch and j > i:
                        break
                    maxlen = ml
                    j += 1
                batch = order[i:j]
                B = len(batch)
                ids = torch.full((B, maxlen), self.tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((B, maxlen), dtype=torch.long)
                for r, k in enumerate(batch):
                    L = ptoks[k]
                    ids[r, maxlen - L:] = torch.tensor(enc[k], dtype=torch.long)
                    mask[r, maxlen - L:] = 1
                ids_dev = ids.to(self.device)
                mask_dev = mask.to(self.device)
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.time()
                g = self.model.generate(
                    input_ids=ids_dev,
                    attention_mask=mask_dev,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    logits_to_keep=1,
                    pad_token_id=self.tok.pad_token_id,
                    eos_token_id=[151645, 151643],
                )
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / max(1, B)
                for r, k in enumerate(batch):
                    outs[k] = self.tok.decode(g[r, maxlen:], skip_special_tokens=True)
                    secs[k] = dt
                del g, ids, mask, ids_dev, mask_dev
                i = j
            return outs, ptoks, secs
        finally:
            self.tok.padding_side = "right"

    @torch.no_grad()
    def next_token_logprobs(self, prompt):
        """단일 프롬프트의 다음 토큰 log-softmax (left-padding 동등성 검증용)."""
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        out = self.model(input_ids=ids, use_cache=False)
        logits = out.logits[0, -1].float()
        return torch.log_softmax(logits, dim=-1).cpu()


def _reset_vram():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cleanup_vram():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read_vram():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.max_memory_allocated() / (2 ** 20),
        torch.cuda.max_memory_reserved() / (2 ** 20),
    )


def _blocks_from_pool(paras, pool_idxs):
    blocks = []
    pid2pool = {}
    for k, pi in enumerate(pool_idxs):
        pid = "P%04d" % (k + 1)
        p = paras[int(pi)]
        blocks.append((pid, p["title"], p["text"]))
        pid2pool[pid] = int(pi)
    return blocks, pid2pool


def precompute_mdr_2k(ctx, scorer, scale, qsel, q0_sim=None, oracle_h=False):
    """MiniLM-MDR 빔 탐색 및 2K 작업기억 채우기 (공유 회수 집합 산출)."""
    t0 = time.time()
    if oracle_h:
        chains = R.beam_search_oracle_h(ctx, scorer, scale, B=4, qsel=qsel)
    else:
        chains = R.beam_search_fixed_k4(ctx, scorer, scale, B=4, K_hops=4, qsel=qsel)
    if q0_sim is None:
        q0_sim = scorer.q0_cosine(qsel)
    ret_sec = (time.time() - t0) / max(1, len(qsel))
    mem_by_q = {qi: R.fill_memory_k4(ctx, qi, chains[qi], budget=2048) for qi in qsel}
    return {
        "chains": chains,
        "mem_by_q": mem_by_q,
        "q0_sim": q0_sim,
        "ret_sec_per_q": ret_sec,
        "total_ret_seconds": ret_sec * len(qsel),
    }


def run_single_call_condition(
    reader, ctx, cond_name, scale, qsel,
    mem_by_q=None, chains_by_q=None, q0_sim=None, rag_order="score_desc",
    ret_sec_per_q=0.0, mem_map=None, max_bs=8,
):
    """단일 최종 판독 호출 조건: closed_book, gold_only, full_32k_nested, rag_32k_mdr, wm_2k_batch, wm_2k_oracle_filter."""
    _reset_vram()
    t_all = time.time()
    prompts, prefills, pid_maps, final_pools, opened_pools = [], [], [], [], []
    run_idx = []
    recs_by_qi = {}

    for row_i, qi in enumerate(qsel):
        q = ctx.qs[qi]
        if cond_name == "closed_book":
            pool_idxs = []
            opened = []
        elif cond_name == "gold_only":
            pool_idxs = [q["own_pool"][p["idx"]] for p in q["paras"] if p["sup"]]
            opened = list(pool_idxs)
        elif cond_name == "full_32k_nested":
            pool_idxs = ctx.subpool_32k_indices(qi)
            opened = list(pool_idxs)
        elif cond_name == "rag_32k_mdr":
            pool_idxs, _ = R.build_rag_32k_indices(
                ctx, qi, scale, chains_by_q[qi], q0_sim[row_i], order_mode=rag_order, max_tokens=32000
            )
            opened = list(pool_idxs)
        elif cond_name in ("wm_2k_batch", "wm_2k_batch_oracle_h"):
            pool_idxs = list(mem_by_q[qi])
            opened = list(pool_idxs)
        elif cond_name == "wm_2k_oracle_filter":
            opened = list(mem_by_q[qi])
            gset = set(q["chain_pool"])
            pool_idxs = [pi for pi in opened if pi in gset]
            if not pool_idxs:
                sc = M.score_one(q, "", [], {}, [], opened_pool_idxs=opened)
                recs_by_qi[qi] = {
                    "qid": q["qid"], "hop": q["hop"], "comp": q["comp"],
                    "cond": cond_name, "scale": scale,
                    "answer_pred": "", "citations": [], "json_ok": True,
                    "gold": q["answer"], "raw": "",
                    "filtered_nonempty": False,
                    "active_prompt_tokens": 0, "final_prompt_tokens": 0,
                    "retrieval_seconds": ret_sec_per_q, "intermediate_seconds": 0.0,
                    "reader_seconds": 0.0, "total_seconds": ret_sec_per_q,
                    **sc,
                }
                continue
        else:
            raise ValueError("알 수 없는 단일 호출 조건: " + str(cond_name))

        blocks, pid2pool = _blocks_from_pool(ctx.paras, pool_idxs)
        pr, pf = W.build_final_prompt(q["question"], blocks)
        prompts.append(pr)
        prefills.append(pf)
        pid_maps.append(pid2pool)
        final_pools.append(pool_idxs)
        opened_pools.append(opened)
        run_idx.append(qi)

    bs = 1 if cond_name in ("full_32k_nested", "rag_32k_mdr") else min(max_bs, 8)
    max_tok_batch = 12000
    outs, ptoks, secs = reader.generate(
        prompts, max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=bs, max_tokens_batch=max_tok_batch
    )
    for k, qi in enumerate(run_idx):
        q = ctx.qs[qi]
        pf = prefills[k]
        out = outs[k]
        ans, cites, _facts, parsed = W.parse_final_output(pf, out)
        sc = M.score_one(q, ans, cites, pid_maps[k], final_pools[k], opened_pool_idxs=opened_pools[k])
        rec = {
            "qid": q["qid"], "hop": q["hop"], "comp": q["comp"],
            "cond": cond_name, "scale": scale,
            "answer_pred": ans, "citations": cites, "json_ok": bool(parsed),
            "gold": q["answer"], "raw": pf + out,
            "active_prompt_tokens": int(ptoks[k]),
            "final_prompt_tokens": int(ptoks[k]),
            "retrieval_seconds": float(ret_sec_per_q),
            "intermediate_seconds": 0.0,
            "reader_seconds": float(secs[k]),
            "total_seconds": float(ret_sec_per_q + secs[k]),
            **sc,
        }
        if cond_name == "wm_2k_oracle_filter":
            rec["filtered_nonempty"] = True
        recs_by_qi[qi] = rec

    recs = [recs_by_qi[qi] for qi in qsel]
    alloc, res = _read_vram()
    _cleanup_vram()
    summary = M.aggregate_records(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={"wall_seconds": time.time() - t_all, "cond": cond_name, "scale": scale}
    )
    return recs, summary


def run_select_reread(
    reader, ctx, scale, qsel, mem_by_q, ret_sec_per_q=0.0, mem_map=None, max_bs=8
):
    """④b wm_select_reread: 2K 문단을 1회 읽어 최대 5개 Pxxxx 포인터 선택 후 원문 재열람 (총 2호출)."""
    _reset_vram()
    t_all = time.time()
    bs = min(max_bs, 8)
    sel_prompts, sel_prefills, sel_maps = [], [], []
    for qi in qsel:
        blocks, pid2pool = _blocks_from_pool(ctx.paras, mem_by_q[qi])
        pr, pf = W.build_select_prompt(ctx.qs[qi]["question"], blocks)
        sel_prompts.append(pr)
        sel_prefills.append(pf)
        sel_maps.append(pid2pool)

    sel_outs, sel_ptoks, sel_secs = reader.generate(
        sel_prompts, max_new_tokens=W.MAX_SELECT_NEW_TOKENS, max_bs=bs, max_tokens_batch=12000
    )

    fin_prompts, fin_prefills, fin_maps, reopens, sel_meta = [], [], [], [], []
    for k, qi in enumerate(qsel):
        pid2pool = sel_maps[k]
        selected_pids, sel_ok, inv_cnt = W.parse_select_output(
            sel_prefills[k], sel_outs[k], valid_pids=pid2pool.keys(), max_k=W.MAX_REOPEN_PASSAGES
        )
        reopen = W.reopen_passages(
            selected_pids, pid2pool, ctx.paras, fallback_pool_idxs=mem_by_q[qi], max_k=W.MAX_REOPEN_PASSAGES
        )
        pr, pf = W.build_final_prompt(ctx.qs[qi]["question"], reopen["blocks"])
        fin_prompts.append(pr)
        fin_prefills.append(pf)
        fin_maps.append(reopen["pid2pool"])
        reopens.append(reopen)
        sel_meta.append((sel_ok, inv_cnt, selected_pids))

    fin_outs, fin_ptoks, fin_secs = reader.generate(
        fin_prompts, max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=bs, max_tokens_batch=12000
    )

    recs = []
    for k, qi in enumerate(qsel):
        q = ctx.qs[qi]
        reopen = reopens[k]
        sel_ok, inv_cnt, selected_pids = sel_meta[k]
        ans, cites, _facts, parsed = W.parse_final_output(fin_prefills[k], fin_outs[k])
        sc = M.score_one(q, ans, cites, fin_maps[k], reopen["pool_idxs"], opened_pool_idxs=mem_by_q[qi])
        recs.append({
            "qid": q["qid"], "hop": q["hop"], "comp": q["comp"],
            "cond": "wm_select_reread", "scale": scale,
            "answer_pred": ans, "citations": cites, "json_ok": bool(parsed),
            "gold": q["answer"], "raw": fin_prefills[k] + fin_outs[k],
            "selected_pids": selected_pids,
            "interm_calls": 1, "interm_json_ok": int(sel_ok),
            "evicted_by_cap": 0, "invalid_pid_cnt": int(inv_cnt),
            "reopen_hash_ok": bool(reopen["hash_ok"]),
            "reopen_fallback": bool(reopen["used_fallback"]),
            "active_prompt_tokens": int(max(sel_ptoks[k], fin_ptoks[k])),
            "select_prompt_tokens": int(sel_ptoks[k]),
            "final_prompt_tokens": int(fin_ptoks[k]),
            "retrieval_seconds": float(ret_sec_per_q),
            "intermediate_seconds": float(sel_secs[k]),
            "reader_seconds": float(fin_secs[k]),
            "total_seconds": float(ret_sec_per_q + sel_secs[k] + fin_secs[k]),
            **sc,
        })
    alloc, res = _read_vram()
    _cleanup_vram()
    summary = M.aggregate_records(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={"wall_seconds": time.time() - t_all, "cond": "wm_select_reread", "scale": scale}
    )
    return recs, summary


def run_iter_evict(
    reader, ctx, scale, qsel, mem_by_q, ret_sec_per_q=0.0, mem_map=None, max_bs=8
):
    """④ wm_iter_evict: 동일 2K 회수 문단을 3문단씩 순차 열람·스크래치패드 갱신·즉시 축출 후 최대 5문단 재열람."""
    _reset_vram()
    t_all = time.time()
    bs = min(max_bs, 8)
    states = {}
    for qi in qsel:
        queue = []
        pid2pool = {}
        for k, pi in enumerate(mem_by_q[qi]):
            pid = "P%04d" % (k + 1)
            p = ctx.paras[int(pi)]
            queue.append((pid, int(pi), p["title"], p["text"]))
            pid2pool[pid] = int(pi)
        states[qi] = {
            "queue": queue,
            "pid2pool": pid2pool,
            "scratch": [],
            "interm_calls": 0,
            "interm_json_ok": 0,
            "evicted_by_cap": 0,
            "invalid_pid_cnt": 0,
            "max_step_tokens": 0,
            "interm_seconds": 0.0,
            "steps_log": [],
        }

    while True:
        active = [qi for qi in qsel if states[qi]["queue"]]
        if not active:
            break
        prompts, prefills, step_valid_pids, step_ptoks = [], [], [], []
        for qi in active:
            st = states[qi]
            cand = st["queue"][:3]
            rest = st["queue"][3:]
            pr, pf, chosen, deferred, ptok = W.pack_active_step_prompt(
                reader.tok, "evict", ctx.qs[qi]["question"], st["scratch"], cand
            )
            st["queue"] = deferred + rest
            st["max_step_tokens"] = max(st["max_step_tokens"], ptok)
            valid_pids = {it["source"] for it in st["scratch"]} | {b[0] for b in chosen}
            prompts.append(pr)
            prefills.append(pf)
            step_valid_pids.append(valid_pids)
            step_ptoks.append(ptok)

        outs, _pt, secs = reader.generate(
            prompts, max_new_tokens=W.MAX_EVICT_NEW_TOKENS, max_bs=bs, max_tokens_batch=12000
        )
        for k, qi in enumerate(active):
            st = states[qi]
            kept, _stext, ok, ev_cnt, inv_cnt = W.parse_evict_output(
                prefills[k], outs[k], st["scratch"], step_valid_pids[k], reader.tok
            )
            st["scratch"] = kept
            st["interm_calls"] += 1
            st["interm_json_ok"] += int(ok)
            st["evicted_by_cap"] += ev_cnt
            st["invalid_pid_cnt"] += inv_cnt
            st["interm_seconds"] += secs[k]
            st["steps_log"].append({"ptok": step_ptoks[k], "ok": bool(ok), "n_scratch": len(kept)})

    fin_prompts, fin_prefills, fin_maps, reopens = [], [], [], []
    for qi in qsel:
        st = states[qi]
        sel_pids = [it["source"] for it in st["scratch"]]
        reopen = W.reopen_passages(
            sel_pids, st["pid2pool"], ctx.paras, fallback_pool_idxs=mem_by_q[qi], max_k=W.MAX_REOPEN_PASSAGES
        )
        pr, pf = W.build_final_prompt(ctx.qs[qi]["question"], reopen["blocks"])
        fin_prompts.append(pr)
        fin_prefills.append(pf)
        fin_maps.append(reopen["pid2pool"])
        reopens.append(reopen)

    fin_outs, fin_ptoks, fin_secs = reader.generate(
        fin_prompts, max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=bs, max_tokens_batch=12000
    )

    recs = []
    for k, qi in enumerate(qsel):
        q = ctx.qs[qi]
        st = states[qi]
        reopen = reopens[k]
        ans, cites, _facts, parsed = W.parse_final_output(fin_prefills[k], fin_outs[k])
        sc = M.score_one(q, ans, cites, fin_maps[k], reopen["pool_idxs"], opened_pool_idxs=mem_by_q[qi])
        recs.append({
            "qid": q["qid"], "hop": q["hop"], "comp": q["comp"],
            "cond": "wm_iter_evict", "scale": scale,
            "answer_pred": ans, "citations": cites, "json_ok": bool(parsed),
            "gold": q["answer"], "raw": fin_prefills[k] + fin_outs[k],
            "scratchpad_final": st["scratch"],
            "interm_calls": st["interm_calls"],
            "interm_json_ok": st["interm_json_ok"],
            "evicted_by_cap": st["evicted_by_cap"],
            "invalid_pid_cnt": st["invalid_pid_cnt"],
            "reopen_hash_ok": bool(reopen["hash_ok"]),
            "reopen_fallback": bool(reopen["used_fallback"]),
            "active_prompt_tokens": int(max(st["max_step_tokens"], fin_ptoks[k])),
            "max_step_prompt_tokens": int(st["max_step_tokens"]),
            "final_prompt_tokens": int(fin_ptoks[k]),
            "retrieval_seconds": float(ret_sec_per_q),
            "intermediate_seconds": float(st["interm_seconds"]),
            "reader_seconds": float(fin_secs[k]),
            "total_seconds": float(ret_sec_per_q + st["interm_seconds"] + fin_secs[k]),
            **sc,
        })
    alloc, res = _read_vram()
    _cleanup_vram()
    summary = M.aggregate_records(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={"wall_seconds": time.time() - t_all, "cond": "wm_iter_evict", "scale": scale}
    )
    return recs, summary


def run_active_route(
    reader, ctx, ml, Demb, scorer, scale, qsel,
    query_mode="q_scratch_passages", alpha=0.2, mem_map=None, max_bs=8
):
    """⑤ wm_active_route: 정제 상태 기반 능동 연상 라우팅 + 자율 종료(t>=2) + 최대 5문단 재열람."""
    _reset_vram()
    t_all = time.time()
    bs = min(max_bs, 8)
    states = {}
    for qi in qsel:
        states[qi] = {
            "viewed": np.zeros(ctx.N, dtype=bool),
            "opened": [],
            "pid2pool": {},
            "next_pid_num": 1,
            "scratch": [],
            "next_query": "",
            "done": False,
            "interm_calls": 0,
            "interm_json_ok": 0,
            "evicted_by_cap": 0,
            "invalid_pid_cnt": 0,
            "max_step_tokens": 0,
            "ret_seconds": 0.0,
            "interm_seconds": 0.0,
            "early_stopped_at": None,
        }

    for step in range(1, 5):
        active = [qi for qi in qsel if not states[qi]["done"]]
        if not active:
            break
        t_ret0 = time.time()
        if step == 1:
            ml_scores = scorer.q0_cosine(active)
            bm_queries = [ctx.qs[qi]["question"] for qi in active]
        else:
            pair_texts, bm_queries = [], []
            for qi in active:
                st = states[qi]
                pt, bq = R.build_active_route_query_pair(
                    ctx.qs[qi]["question"], st["scratch"], st["next_query"],
                    ctx.paras, st["pid2pool"], query_mode
                )
                pair_texts.append(pt)
                bm_queries.append(bq)
            qm = ml.query_pair_matrix(pair_texts, count=True)
            ml_scores = (qm @ Demb.T).cpu().numpy()
        ml_dt_per_q = (time.time() - t_ret0) / max(1, len(active))

        prompts, prefills, step_valid_pids, run_active = [], [], [], []
        for r, qi in enumerate(active):
            st = states[qi]
            tb0 = time.time()
            s_bm = ctx.bm25.score(bm_queries[r]) if alpha > 0.0 else None
            bm_dt = time.time() - tb0
            valid_mask = ctx.cand[scale][qi] & (~st["viewed"])
            comb = R.combine_ml_bm25_scores(ml_scores[r], s_bm, valid_mask, alpha)
            top3 = R.select_topk_unviewed(comb, k=3)
            st["ret_seconds"] += ml_dt_per_q + bm_dt
            if not top3:
                st["done"] = True
                continue
            cand = []
            for pi in top3:
                pid = "P%04d" % st["next_pid_num"]
                st["next_pid_num"] += 1
                p = ctx.paras[pi]
                cand.append((pid, pi, p["title"], p["text"]))
            pr, pf, chosen, _deferred, ptok = W.pack_active_step_prompt(
                reader.tok, "route", ctx.qs[qi]["question"], st["scratch"], cand
            )
            for pid, pi, _t, _x in chosen:
                st["viewed"][pi] = True
                st["opened"].append(pi)
                st["pid2pool"][pid] = pi
            st["max_step_tokens"] = max(st["max_step_tokens"], ptok)
            valid_pids = {it["source"] for it in st["scratch"]} | {b[0] for b in chosen}
            prompts.append(pr)
            prefills.append(pf)
            step_valid_pids.append(valid_pids)
            run_active.append(qi)

        if not run_active:
            break

        outs, _pt, secs = reader.generate(
            prompts, max_new_tokens=W.MAX_ROUTE_NEW_TOKENS, max_bs=bs, max_tokens_batch=12000
        )
        for k, qi in enumerate(run_active):
            st = states[qi]
            kept, _stext, suf, nq, ok, ev_cnt, inv_cnt = W.parse_route_output(
                prefills[k], outs[k], st["scratch"], step_valid_pids[k], reader.tok
            )
            st["scratch"] = kept
            st["next_query"] = nq
            st["interm_calls"] += 1
            st["interm_json_ok"] += int(ok)
            st["evicted_by_cap"] += ev_cnt
            st["invalid_pid_cnt"] += inv_cnt
            st["interm_seconds"] += secs[k]
            if step >= 2 and suf and len(kept) >= 1:
                st["done"] = True
                st["early_stopped_at"] = step

    fin_prompts, fin_prefills, fin_maps, reopens = [], [], [], []
    for qi in qsel:
        st = states[qi]
        sel_pids = [it["source"] for it in st["scratch"]]
        reopen = W.reopen_passages(
            sel_pids, st["pid2pool"], ctx.paras, fallback_pool_idxs=st["opened"], max_k=W.MAX_REOPEN_PASSAGES
        )
        pr, pf = W.build_final_prompt(ctx.qs[qi]["question"], reopen["blocks"])
        fin_prompts.append(pr)
        fin_prefills.append(pf)
        fin_maps.append(reopen["pid2pool"])
        reopens.append(reopen)

    fin_outs, fin_ptoks, fin_secs = reader.generate(
        fin_prompts, max_new_tokens=W.MAX_FINAL_NEW_TOKENS, max_bs=bs, max_tokens_batch=12000
    )

    recs = []
    for k, qi in enumerate(qsel):
        q = ctx.qs[qi]
        st = states[qi]
        reopen = reopens[k]
        ans, cites, _facts, parsed = W.parse_final_output(fin_prefills[k], fin_outs[k])
        sc = M.score_one(q, ans, cites, fin_maps[k], reopen["pool_idxs"], opened_pool_idxs=st["opened"])
        recs.append({
            "qid": q["qid"], "hop": q["hop"], "comp": q["comp"],
            "cond": "wm_active_route", "scale": scale,
            "query_mode": query_mode, "alpha": float(alpha),
            "answer_pred": ans, "citations": cites, "json_ok": bool(parsed),
            "gold": q["answer"], "raw": fin_prefills[k] + fin_outs[k],
            "scratchpad_final": st["scratch"],
            "early_stopped_at": st["early_stopped_at"],
            "n_opened": len(st["opened"]),
            "interm_calls": st["interm_calls"],
            "interm_json_ok": st["interm_json_ok"],
            "evicted_by_cap": st["evicted_by_cap"],
            "invalid_pid_cnt": st["invalid_pid_cnt"],
            "reopen_hash_ok": bool(reopen["hash_ok"]),
            "reopen_fallback": bool(reopen["used_fallback"]),
            "active_prompt_tokens": int(max(st["max_step_tokens"], fin_ptoks[k])),
            "max_step_prompt_tokens": int(st["max_step_tokens"]),
            "final_prompt_tokens": int(fin_ptoks[k]),
            "retrieval_seconds": float(st["ret_seconds"]),
            "intermediate_seconds": float(st["interm_seconds"]),
            "reader_seconds": float(fin_secs[k]),
            "total_seconds": float(st["ret_seconds"] + st["interm_seconds"] + fin_secs[k]),
            **sc,
        })
    alloc, res = _read_vram()
    _cleanup_vram()
    summary = M.aggregate_records(
        recs, mem_map=mem_map, peak_alloc_mib=alloc, peak_res_mib=res,
        extra={
            "wall_seconds": time.time() - t_all, "cond": "wm_active_route",
            "scale": scale, "query_mode": query_mode, "alpha": float(alpha),
        }
    )
    return recs, summary
