"""Sprint 4 (advisor_revision_s4) G1~G7+ · A1~A4 · B2 · M1~M4 100% CPU 단위·AST 가드레일 테스트 스위트.

실행 (CUDA_VISIBLE_DEVICES="" 필수):
  python -m pytest test_s4_guardrails.py -v
"""
import ast
import os
import pathlib

import numpy as np
import pytest
import torch

import s4_env as E
import s4_backbone_adapter as BA
import s4_p4_gen as P4G
import s4_phi4_lora_rbs as PHI4
import s4_stats_cr1 as ST
import s4_track1_baselines as T1

CODE_DIR = pathlib.Path(__file__).resolve().parent

# G3 추론 경로 금지 오라클 키 목록
FORBIDDEN_ORACLE_KEYS = frozenset({
    "gold",
    "aliases",
    "answer_aliases",
    "chain",
    "chain_pool",
    "own_pool",
    "supporting_facts",
    "question_decomposition",
    "paragraph_support_idx",
    "gold_prev_answer",
    "gold_passages",
    "gold_titles",
    "is_supporting",
})

INFERENCE_FILES = (
    "s4_backbone_adapter.py",
    "s4_p4_gen.py",
    "s4_track1_baselines.py",
    "s4_phi4_lora_rbs.py",
    "s4_run_track1.py",
    "s4_run_track2.py",
    "s4_run_track3.py",
)


class OracleAstVisitor(ast.NodeVisitor):
    """G3 AST 감사기: 추론 경로 모듈 내 오라클 키 첨자 접근 또는 .get(...) 호출을 정적 탐지."""

    def __init__(self, filename: str):
        self.filename = filename
        self.violations = []

    def _const_str(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    def visit_Subscript(self, node: ast.Subscript):
        key = self._const_str(node.slice)
        if key in FORBIDDEN_ORACLE_KEYS:
            self.violations.append((self.filename, node.lineno, f"subscript[{key!r}]"))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop", "setdefault"):
            if node.args:
                key = self._const_str(node.args[0])
                if key in FORBIDDEN_ORACLE_KEYS:
                    self.violations.append((self.filename, node.lineno, f".{node.func.attr}({key!r})"))
        self.generic_visit(node)


# ------------------------------ G3: AST 오라클 무접근 · InferenceInput · MiniLM 0% ------------------------------
def test_g3_oracle_ast_visitor_clean_on_all_inference_modules():
    all_violations = []
    for fn in INFERENCE_FILES:
        src = (CODE_DIR / fn).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fn)
        vis = OracleAstVisitor(fn)
        vis.visit(tree)
        all_violations.extend(vis.violations)
    assert all_violations == [], f"G3 AST 오라클 키 위반 탐지: {all_violations}"


def test_g3_oracle_ast_visitor_catches_synthetic_leak():
    bad_src = 'def leak(q):\n    a = q["chain_pool"]\n    b = q.get("supporting_facts", [])\n    return a, b\n'
    vis = OracleAstVisitor("synthetic_bad.py")
    vis.visit(ast.parse(bad_src))
    assert len(vis.violations) == 2


def test_g3_inference_input_stripping_and_immutability():
    raw_row = {
        "qid": "q_001",
        "question": "Who founded Lake Alder?",
        "answer": "Mira Venn",
        "chain_pool": [1, 2],
        "hop": 2,
        "comp": "C001",
    }
    inp = E.to_inference_input(raw_row)
    assert isinstance(inp, E.InferenceInput)
    assert inp.qid == "q_001" and inp.question == "Who founded Lake Alder?"
    assert not hasattr(inp, "answer") and not hasattr(inp, "chain_pool")
    with pytest.raises(Exception):
        inp.question = "mutated"  # frozen dataclass


def test_g3_no_minilm_in_phi4_single_backbone():
    src = (CODE_DIR / "s4_phi4_lora_rbs.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "minilm" not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "minilm" not in node.module.lower()


def test_m1_no_qwen_chatml_hardcoding_in_s4_modules():
    for fn in ("s4_backbone_adapter.py", "s4_p4_gen.py", "s4_track1_baselines.py"):
        src = (CODE_DIR / fn).read_text(encoding="utf-8")
        assert "<|im_start|>" not in src, f"M1 위반: {fn} 에 Qwen ChatML 하드코딩 잔존"


# ------------------------------ G1: 단회 개봉 금고 (BlindHoldoutVault) ------------------------------
def test_g1_blind_holdout_vault_lock_and_single_open(tmp_path):
    split_p = tmp_path / "blind_holdout.json"
    cfg_p = tmp_path / "locked_cfg.json"
    E.jdump([{"qid": "b1", "question": "Q1"}], str(split_p))

    vault = E.BlindHoldoutVault(max_opens=1)
    # 1) 잠금 파일 부재 -> PermissionError
    with pytest.raises(PermissionError):
        vault.open_holdout(str(split_p), str(cfg_p), key="test_g1")

    # 2) go=False -> PermissionError
    E.jdump({"go": False}, str(cfg_p))
    with pytest.raises(PermissionError):
        vault.open_holdout(str(split_p), str(cfg_p), key="test_g1")

    # 3) go=True -> 1회 성공, 2회 PermissionError
    E.jdump({"go": True}, str(cfg_p))
    data = vault.open_holdout(str(split_p), str(cfg_p), key="test_g1")
    assert len(data) == 1 and data[0]["qid"] == "b1"
    with pytest.raises(PermissionError):
        vault.open_holdout(str(split_p), str(cfg_p), key="test_g1")


# ------------------------------ A1 / B2 / M2: 다중 백본 어댑터 · KV · RoPE 캡 · 파서 ------------------------------
def test_b2_rope_safe_32k_cap_and_config_kv_mib():
    # Config 기반 KV MiB/1K 검증
    qwen_kv = BA.kv_mib_per_1k_from_config({"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128})
    phi4_kv = BA.kv_mib_per_1k_from_config({"num_hidden_layers": 32, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128})
    min8_kv = BA.kv_mib_per_1k_from_config({"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128})
    assert abs(qwen_kv - 144.0) < 1e-6
    assert abs(phi4_kv - 128.0) < 1e-6
    assert abs(min8_kv - 144.0) < 1e-6

    # 실측 past_key_values 바이트 계측 검증 (2 layers x K,V x [1, 8, 128, 64] bf16)
    fake_past = tuple(
        (torch.zeros((1, 8, 128, 64), dtype=torch.bfloat16), torch.zeros((1, 8, 128, 64), dtype=torch.bfloat16))
        for _ in range(2)
    )
    expected_mib = (2 * 2 * 1 * 8 * 128 * 64 * 2) / (2 ** 20)
    assert abs(BA.compute_kv_mib_from_past(fake_past) - expected_mib) < 1e-9

    # Ministral-8B max_pos=32768 RoPE 안전 캡 불변식 (명시적 margin=64 호환 + 기본 margin=256)
    cap_min = BA.compute_rope_safe_32k_cap(32768, prompt_ovh=600, max_new_tokens=320, margin=64)
    assert cap_min == 31784
    assert cap_min + 600 + 320 + 64 <= 32768
    assert BA.compute_rope_safe_32k_cap(131072, prompt_ovh=600, max_new_tokens=320, margin=64) == 32000

    # #312/#319 회귀 방지: MAX_NEW_TOKENS_ZONE_G=512, ROPE_SAFETY_MARGIN=256 및 Ministral-8B 실측 ovh=574 기준 31426 <= 31800
    assert BA.MAX_NEW_TOKENS_ZONE_G == 512
    assert BA.ROPE_SAFETY_MARGIN == 256
    assert "NEVER summarize unused or irrelevant passages." in BA.INSTR_ZONE_G
    cap_min_def = BA.compute_rope_safe_32k_cap(32768, prompt_ovh=574, max_new_tokens=BA.MAX_NEW_TOKENS_ZONE_G)
    assert cap_min_def == 31426 and cap_min_def <= 31800
    assert cap_min_def + 574 + BA.MAX_NEW_TOKENS_ZONE_G + BA.ROPE_SAFETY_MARGIN <= 32768
    assert BA.compute_rope_safe_32k_cap(131072, prompt_ovh=574, max_new_tokens=BA.MAX_NEW_TOKENS_ZONE_G) == 32000
    assert BA.compute_rope_safe_32k_cap(262144, prompt_ovh=574, max_new_tokens=BA.MAX_NEW_TOKENS_ZONE_G) == 32000
    min_dir = BA.BACKBONE_SPECS["ministral_8b"]["path"]
    if os.path.isdir(min_dir) and os.path.isfile(os.path.join(min_dir, "tokenizer_config.json")):
        min_ad = BA.BackboneAdapter("ministral_8b", load_model=False)
        real_cap = min_ad.rope_safe_32k_cap(zone="G", max_new_tokens=BA.MAX_NEW_TOKENS_ZONE_G)
        assert real_cap <= 31800, f"실측 Ministral-8B rope_cap 위반: {real_cap} > 31800"
        assert real_cap + min_ad.prompt_overhead_tokens(zone="G") + BA.MAX_NEW_TOKENS_ZONE_G + BA.ROPE_SAFETY_MARGIN <= 32768


def test_a1_parser_code_fence_lenient_and_status():
    p1 = BA.parse_structured_output(
        '{"facts": [',
        '{"source": "P0001", "fact": "Lake Alder was named after Mira Venn."}], "answer": "1802", "citations": ["P0001"], "status": "SUFFICIENT"}',
    )
    assert p1["json_ok"] and p1["answer"] == "1802" and p1["status"] == "SUFFICIENT"

    # 코드펜스 래핑 복구
    p2 = BA.parse_structured_output(
        "",
        '```json\n{"facts": [], "answer": "Tarsa", "citations": ["P0002"], "status": "NEED_MORE"}\n```',
    )
    assert p2["json_ok"] and p2["answer"] == "Tarsa" and p2["status"] == "NEED_MORE"

    # 절단 JSON + So the answer is 관대 복구
    p3 = BA.parse_structured_output('{"facts": [', '{"source": "P0001", "fact": "x"}], "answer": "Norlandia", "citations": ["P0001"')
    assert (not p3["json_ok"]) and p3["parse_ok"] and p3["answer"] == "Norlandia"

    p4 = BA.parse_structured_output("", "Mira Venn lived in Norlandia. So the answer is: 1802.")
    assert p4["parse_ok"] and p4["answer"] == "1802"


# ------------------------------ G4 / G5: 동적 마스크 · W-비례 예산 · P3-Gen / P4-Gen CPU 실행 ------------------------------
def _make_synth_archive(n_paras: int = 40):
    paras = []
    for i in range(n_paras):
        paras.append({
            "title": f"Entity_{i}",
            "text": f"Entity_{i} connects to Entity_{(i + 1) % n_paras} in year {1800 + i}. "
                    + " ".join(f"detail{i}_{k}" for k in range(18)),
        })
    return paras


def test_g4_w_proportional_budget_dynamic_mask_and_non_shrinking_anchor():
    bud = P4G.compute_w_proportional_budget(W=2048, note_tok=180, p75_chunk_tok=120)
    assert bud["note_cap"] == 246
    assert bud["passage_budget"] == 2048 - 180
    assert bud["fresh_floor"] >= int(round(0.40 * bud["passage_budget"]))
    assert bud["keep_cap"] + bud["fresh_floor"] == bud["passage_budget"]

    # G4 동적 마스크: actual_retained_ids, cited_1, opened_ge2 만 차폐하고 미인용 꼬리는 개방
    mask = P4G.build_dynamic_banned_mask(
        num_paras=20,
        mask_mode="ban_kept_and_rejected",
        opened_all={0, 1, 2, 3, 4, 5, 6, 7},
        actual_retained_ids={0, 1},
        cited_1={2},
        opened_round_ge2={6, 7},
    )
    assert not mask[0] and not mask[1] and not mask[2] and not mask[6] and not mask[7]
    assert mask[3] and mask[4] and mask[5]  # 1차 미인용 꼬리는 재개방됨!

    # 비축소 앵커 불변식: 2개 앵커 -> 1개 미완결 감사 시 축소 금지
    ntok_arr = [100] * 20
    prev_steps = [
        {"source": "P0001", "global_pi": 0, "fact": "Fact A"},
        {"source": "P0002", "global_pi": 1, "fact": "Fact B"},
    ]
    aud_shrink = {"chain_closed": False, "verified_pool_idxs": [5], "verified_steps": [{"source": "P0001", "global_pi": 5, "fact": "Weak"}]}
    anc, steps = P4G.update_non_shrinking_anchor([0, 1], prev_steps, aud_shrink, ntok_arr, anchor_cap=900)
    assert anc == [0, 1] and len(steps) == 2

    # 2단계 ID 재매핑 및 note_cap 엄수 + Provisional answer 배제
    mock_ad = BA.MockBackboneAdapter(lambda p, m, r: BA.GenResult("", 10, 1, 0.0, False, 1.0))
    note_blk, ntok = P4G.build_remapped_note_block(prev_steps, "Find Entity_2 year", [10, 1, 12], mock_ad, note_cap=246)
    assert "[P0002]" in note_blk and "[(unretained)]" in note_blk
    assert "Provisional" not in note_blk
    assert ntok <= 246


def test_g5_p3_gen_and_p4_gen_cpu_end_to_end():
    paras = _make_synth_archive(30)
    round_counter = {"qa": 0, "aud": 0}

    def _responder(prompt: str, max_new: int, ret_probs: bool):
        if "Audit JSON:" in prompt:
            round_counter["aud"] += 1
            if round_counter["aud"] >= 2:
                txt = '{"source": "P0001", "fact": "Entity_0 links Entity_1."}], "verified_sources": ["P0001"], "missing_link": "none", "missing_query": "", "chain_closed": true}'
            else:
                txt = '{"source": "P0001", "fact": "Entity_0 links Entity_1."}], "verified_sources": ["P0001"], "missing_link": "Need Entity_2 year", "missing_query": "Entity_2 year", "chain_closed": false}'
            return BA.GenResult(txt, prompt_tokens=300, generated_tokens=40, seconds=0.001, truncated=False, kv_mib_theoretical=42.0)
        round_counter["qa"] += 1
        if round_counter["qa"] == 1:
            txt = '{"source": "P0001", "fact": "Entity_0 links Entity_1."}], "answer": "1801", "citations": ["P0001"], "status": "NEED_MORE"}'
        else:
            txt = '{"source": "P0001", "fact": "Entity_0 links Entity_1."}], "answer": "1802", "citations": ["P0001", "P0002"], "status": "SUFFICIENT"}'
        return BA.GenResult(txt, prompt_tokens=600, generated_tokens=35, seconds=0.001, truncated=False, kv_mib_theoretical=84.0)

    ad = BA.MockBackboneAdapter(_responder)
    ntok_arr = ad.passage_token_lengths(paras)
    inp = P4G.InferenceInput(qid="synth_1", question="What year is linked to Entity_2?")

    def _ret_fn(anchor_idxs, mq, dense_mode, valid_new):
        s_d = np.linspace(1.0, 0.1, len(paras))
        s_b = np.linspace(0.2, 1.2, len(paras))
        return s_d, s_b

    # G3 타입 가드 확인: raw dict 전달 시 AssertionError
    with pytest.raises(AssertionError):
        P4G.run_episode({"qid": "x", "question": "y"}, paras, ntok_arr, [0, 1, 2, 3], ad, _ret_fn, mode="p4_gen")

    res_p4 = P4G.run_episode(inp, paras, ntok_arr, [0, 1, 2, 3], ad, _ret_fn, mode="p4_gen", W=512, R_max=4)
    assert res_p4["answer_pred"] == "1802"
    assert res_p4["stopped_round"] == 2 and res_p4["stop_reason"] == "chain_closed"
    assert res_p4["passage_tokens"] + res_p4["note_tokens"] <= 512
    assert res_p4["r2_snapshot"]["answer_pred"] == "1802"

    # P3-Gen (-Note, R=2, Shared Pass1/Aud1) 실행 검증
    res_p3 = P4G.run_episode(
        inp, paras, ntok_arr, [0, 1, 2, 3], ad, _ret_fn,
        mode="p3_gen", W=512, R_max=2,
        shared_pass1=res_p4["shared_pass1_cache"],
        shared_audit1=res_p4["shared_audit1_cache"],
    )
    assert res_p3["note_tokens"] == 0
    assert res_p3["passage_tokens"] <= 512
    assert res_p3["answer_pred"] == "1802"


# ------------------------------ Track 1: 7개 대표 기존 알고리즘 CPU 완주 검증 ------------------------------
def test_track1_all_7_baselines_cpu_end_to_end():
    paras = _make_synth_archive(36)

    def _responder(prompt: str, max_new: int, ret_probs: bool):
        if "Classify each passage" in prompt:
            txt = '], "ambiguous": ["P0001"]}'
            return BA.GenResult(txt, 400, 12, 0.001, False, 56.0)
        if "Rewrite a concise search query" in prompt:
            txt = 'Entity_2 year"}'
            return BA.GenResult(txt, 150, 8, 0.001, False, 21.0)
        if "Next sentence:" in prompt or "Reasoning step" in prompt:
            if ret_probs:
                toks = ["Entity_0", " links", " to", " Entity_2."]
                probs = [0.95, 0.85, 0.15, 0.90]  # 0.15 < theta=0.4 -> FLARE 재검색 트리거!
                return BA.GenResult("".join(toks), 450, 4, 0.001, False, 63.0, [1, 2, 3, 4], probs, toks)
            return BA.GenResult("Entity_2 connects to 1802. So the answer is: 1802.", 450, 12, 0.001, False, 63.0)
        txt = '{"source": "P0001", "fact": "Entity_2 year is 1802."}], "answer": "1802", "citations": ["P0001"]}'
        return BA.GenResult(txt, 500, 30, 0.001, False, 70.0)

    ad = BA.MockBackboneAdapter(_responder)
    ntok_arr = ad.passage_token_lengths(paras)
    inp = P4G.InferenceInput(qid="t1_q1", question="What year corresponds to Entity_2?")
    pool_p1 = [0, 1, 2, 3]
    top30 = list(range(30))

    def _sent_scorer(q, sents):
        return np.linspace(1.0, 0.1, len(sents))

    def _txt_ret(q, valid_mask):
        sc = np.linspace(0.1, 2.0, len(paras))
        return np.where(valid_mask, sc, -1e9)

    W_cap = 512
    r1 = T1.run_recomp_extractive_2k(inp, paras, top30, ad, _sent_scorer, W=W_cap)
    r2 = T1.run_crag_selective_2k(inp, paras, ntok_arr, top30, ad, _txt_ret, W=W_cap, min_correct=2)
    r3 = T1.run_flare_direct_2k(inp, paras, ntok_arr, pool_p1, ad, _txt_ret, W=W_cap, R_max=3, theta=0.4, k_step=2)
    r4 = T1.run_iter_retgen(inp, paras, ntok_arr, pool_p1, ad, _txt_ret, regime="2k", W=W_cap, R_max=3, k_step=2)
    r5 = T1.run_iter_retgen(inp, paras, ntok_arr, pool_p1, ad, _txt_ret, regime="native", W=W_cap, R_max=3, k_step=2)
    r6 = T1.run_ircot(inp, paras, ntok_arr, pool_p1, ad, _txt_ret, regime="2k", W=W_cap, R_max=3, k_step=2)
    r7 = T1.run_ircot(inp, paras, ntok_arr, pool_p1, ad, _txt_ret, regime="native", W=W_cap, R_max=3, k_step=2)

    all_res = [r1, r2, r3, r4, r5, r6, r7]
    assert [r["algo"] for r in all_res] == list(T1.TRACK1_ALGORITHMS)
    for r in all_res:
        assert r["answer_pred"] == "1802" and r["parse_ok"]
        assert r["total_compute_tokens"] > 0 and r["peak_active_prompt_tokens"] > 0
        if r["regime"] == "regime_a_2k":
            assert r["passage_tokens"] + r["state_tokens"] <= W_cap
    # Native 는 누적 풀 크기가 2K 캡보다 크거나 같음
    assert len(r5["pool_idxs"]) >= len(r4["pool_idxs"])
    # CRAG 재작성 재회수(2라운드) 발화 확인
    assert r2["rounds_used"] == 2
    # tune_dev 98% 파싱 게이트 검증
    locked = T1.lock_track1_hyperparams({"flare_direct_2k": [{"theta": 0.4, "parse_ok_rate": 0.99, "ans_f1": 50.0}]})
    assert locked["go"] is True


# ------------------------------ A2 / M4: Phi-4-mini LongRoPE L21 Split-Prefix & LoRA OFF 무손상 ------------------------------
def test_a2_phi4_longrope_split_prefix_and_lora_off_lossless():
    assert PHI4.relative_target_layer(32, 0.67) == 21
    assert PHI4.relative_target_layer(36, 0.67) == 24

    cfg, wrapper = PHI4.build_tiny_phi3_for_cpu_test(num_hidden_layers=16, hidden_size=64, seed=E.SEED)
    assert wrapper.target_layer == 11
    # 융합 4모듈(qkv_proj, o_proj, gate_up_proj, down_proj) 주입 확인
    injected_leaves = {name.split(".")[-1] for name, _ in wrapper.lora_modules}
    assert injected_leaves == set(PHI4.PHI4_TARGET_PROJS)

    torch.manual_seed(123)
    ids = torch.randint(1, 200, (2, 12), dtype=torch.long)
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0

    # A2 게이트 1: LoRA B=0 초기화 시 Split-Prefix L11 == 순정 hidden_states[11] (< 1e-5)
    eq_rep = PHI4.verify_split_prefix_equivalence(wrapper, ids, mask, atol=1e-5)
    assert eq_rep["passed"] and eq_rep["max_abs_diff"] < 1e-5

    # 기준 로짓 기록 (LoRA OFF)
    wrapper.set_lora_enabled(False)
    with torch.no_grad():
        base_logits = wrapper.model(input_ids=ids, attention_mask=mask, use_cache=False).logits.clone()

    # Split-Prefix GradCache 1스텝 CPU 역전파 (동결 접두층 grad==None, LoRA/Head 갱신)
    d_in = cfg.hidden_size
    head = PHI4.DualHead(
        torch.zeros(d_in), torch.ones(d_in), torch.zeros(d_in), torch.ones(d_in),
        d_in=d_in, d_h=32, d_out=16, seed=E.SEED,
    )
    opt = torch.optim.AdamW(list(wrapper.lora_parameters()) + list(head.parameters()), lr=1e-2)
    q_ids = torch.randint(1, 200, (4, 10), dtype=torch.long)
    q_mask = torch.ones_like(q_ids)
    p_ids = torch.randint(1, 200, (6, 10), dtype=torch.long)
    p_mask = torch.ones_like(p_ids)
    pos_idx = torch.arange(4, dtype=torch.long)
    cand_idx = torch.arange(6, dtype=torch.long)
    chain_idx = torch.arange(4, dtype=torch.long).unsqueeze(1)

    loss = PHI4.train_step_gradcache(
        wrapper, head, q_ids, q_mask, p_ids, p_mask, pos_idx, chain_idx, cand_idx,
        optimizer=opt, tau=0.05, micro_bs=2, use_checkpoint=True,
    )
    assert np.isfinite(loss) and loss > 0.0
    # 동결 하부 접두층(layers[0..lora_start-1])은 그래디언트 0(None) 유지
    for li in range(0, wrapper.lora_start):
        for p in wrapper.inner.layers[li].parameters():
            assert p.grad is None
    # 비영 LoRA 학습 후에도 LoRA OFF 시 기저 로짓 max_abs_diff == 0.0
    off_rep = PHI4.verify_lora_off_lossless(wrapper, ids, mask, baseline_logits=base_logits)
    assert off_rep["passed"] and off_rep["max_abs_diff"] == 0.0


# ------------------------------ G7+: CR1 t(G-1) · Wilcoxon · Holm · Joint · Bootstrap 차단 ------------------------------
def test_g7_stats_cr1_wilcoxon_holm_and_bootstrap_guard():
    # Student-t 임계값 정확도 검증 (df=10 -> 2.228139, df=52 -> 2.006647)
    assert abs(ST.student_t_crit(10, alpha=0.05) - 2.22813885) < 1e-5
    assert abs(ST.student_t_crit(52, alpha=0.05) - 2.00664680) < 1e-5

    # G7+ 하드 차단 1: G = 3 < 10 -> ValueError
    with pytest.raises(ValueError):
        ST.guarded_cluster_bootstrap_diff([1, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0], ["C1", "C1", "C2", "C2", "C3", "C3"])

    # G7+ 하드 차단 2: G = 12 >= 10 이지만 단일 거대 군집 때문에 G_eff < 8.0 -> ValueError
    skew_comps = ["C0"] * 50 + [f"C{i}" for i in range(1, 12)]
    a_sk = [1.0] * len(skew_comps)
    b_sk = [0.0] * len(skew_comps)
    cs = ST.cluster_structure(skew_comps)
    assert cs["G"] == 12 and cs["G_eff"] < 8.0
    with pytest.raises(ValueError):
        ST.guarded_cluster_bootstrap_diff(a_sk, b_sk, skew_comps)

    # 정상 균형 군집 (G=20, 각 5문항 -> G_eff=20.0): CR1 + Wilcoxon + Bootstrap 모두 통과
    rng = np.random.RandomState(E.SEED)
    comps = [f"C{g}" for g in range(20) for _ in range(5)]
    b_vals = rng.uniform(0.2, 0.5, size=100)
    a_vals = np.clip(b_vals + 0.15 + rng.normal(0.0, 0.05, size=100), 0.0, 1.0)
    rep = ST.paired_significance_report(a_vals, b_vals, comps, n_boot=500, seed=E.SEED)
    assert rep["G"] == 20 and abs(rep["G_eff"] - 20.0) < 1e-9
    assert rep["cr1_t"]["superior"] and rep["cluster_wilcoxon"]["significant"] and rep["concordant_significant"]
    assert rep["bootstrap_allowed_g7"] and rep["bootstrap"] is not None

    # Holm-Bonferroni & Joint F1 / both_awm1 검증
    hb = ST.holm_bonferroni([0.005, 0.04, 0.20], alpha=0.05)
    assert abs(hb[0]["p_adj"] - 0.015) < 1e-12 and hb[0]["rejected"] is True
    assert abs(hb[1]["p_adj"] - 0.080) < 1e-12 and hb[1]["rejected"] is False

    jm = ST.compute_joint_metrics(em=1.0, f1=0.8, sup_em=0.0, sup_f1=0.5)
    assert jm["joint_em"] == 0.0 and abs(jm["joint_f1"] - 0.4) < 1e-12

    recs_a = [{"qid": f"q{i}", "comp": f"C{i%10}", "active_wm_complete": 1.0 if i < 12 else 0.0, "em": 1.0, "f1": 0.9, "sup_em": 1.0, "sup_f1": 0.8} for i in range(20)]
    recs_b = [{"qid": f"q{i}", "comp": f"C{i%10}", "active_wm_complete": 1.0 if i < 10 else 0.0, "em": 0.0, "f1": 0.4, "sup_em": 0.0, "sup_f1": 0.5} for i in range(20)]
    m_awm = ST.matched_both_awm1_report(recs_a, recs_b)
    assert m_awm["n_both_awm1"] == 10 and m_awm["metrics"]["joint_f1"]["cr1_t"]["diff"] > 0.0


# ------------------------------ Patch P-1 ~ P-4 회귀 테스트 (#300/#301) ------------------------------
def test_p1_round2_dropped_pool1_slot_not_blacklisted():
    """Patch P-1: keep_cap 초과로 탈락한 pool_1[:4] 슬롯이 Round 2 valid_new 에서 조기 차폐되지 않아야 함."""
    paras = _make_synth_archive(20)
    ntok_arr = [120] * 20  # 120 tok/passage -> W=400, keep_cap=160 -> 최대 1문단만 실제 보존!
    seen_valid_masks = []

    def _responder(prompt: str, max_new: int, ret_probs: bool):
        if "Audit JSON:" in prompt:
            txt = '{"source": "P0001", "fact": "Entity_0."}], "verified_sources": ["P0001"], "missing_link": "Need Entity_3", "missing_query": "Entity_3", "chain_closed": false}'
            return BA.GenResult(txt, 200, 30, 0.001, False, 28.0)
        txt = '{"source": "P0001", "fact": "Entity_0."}], "answer": "1800", "citations": ["P0001"], "status": "NEED_MORE"}'
        return BA.GenResult(txt, 300, 25, 0.001, False, 42.0)

    def _ret_fn(anchor_idxs, mq, dense_mode, valid_new):
        seen_valid_masks.append(valid_new.copy())
        return np.linspace(1.0, 0.1, 20), np.zeros(20)

    ad = BA.MockBackboneAdapter(_responder)
    inp = E.InferenceInput(qid="p1_test", question="Find Entity_3?")
    # pool_1 = [0, 1, 2] (360 <= 400). Round 1 인용은 P0001(=0)만 -> keep_cap=160 이므로 0만 보존되고 1, 2는 탈락!
    P4G.run_episode(inp, paras, ntok_arr, [0, 1, 2], ad, _ret_fn, mode="p3_gen", W=400, R_max=2, k_keep=4, mask_mode="ban_kept_and_rejected")
    assert len(seen_valid_masks) == 1
    m2 = seen_valid_masks[0]
    assert not m2[0]          # 실제 보존 & 인용된 0번은 차폐
    assert m2[1] and m2[2]    # keep_cap 으로 잘려 탈락한 pool_1[1..2] 은 Round 2 에서 정상 개방!


def test_p2_generate_batch_left_padding_and_order_preservation():
    """Patch P-2: BackboneAdapter.generate_batch 의 left-padding 강제, 순서 복원, padding_side 원복 검증."""
    class _DummyTok:
        pad_token_id = 0
        padding_side = "right"
        def __call__(self, text, add_special_tokens=False):
            # 문자열 길이에 비례하는 결정적 ID 목록
            return {"input_ids": [10 + (i % 50) for i in range(max(1, len(text.split())))]}
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(x) for x in ids if x != 2)

    observed = {}
    class _DummyModel:
        def generate(self, input_ids, attention_mask, max_new_tokens, **kwargs):
            observed["padding_side_during_gen"] = ad.tok.padding_side
            observed["input_shape"] = tuple(input_ids.shape)
            # 짧은 시퀀스는 왼쪽이 0(pad)이고 오른쪽이 1(real) 이어야 함
            observed["left_padded_ok"] = bool(attention_mask[0, 0].item() == 0 and attention_mask[0, -1].item() == 1)
            B = input_ids.shape[0]
            # 각 행의 실제 입력 길이 합을 생성 토큰으로 에코해 원래 순서 복원 검증
            lens = attention_mask.sum(dim=1, keepdim=True)
            eos_col = torch.full((B, 1), 2, dtype=torch.long)
            return torch.cat([input_ids, lens + 100, eos_col], dim=1)

    ad = BA.BackboneAdapter.__new__(BA.BackboneAdapter)
    ad.tok = _DummyTok()
    ad.model = _DummyModel()
    ad.device = "cpu"
    ad.max_position_embeddings = 1024
    ad.kv_mib_per_1k = 144.0
    ad.eos_token_ids = [2]
    ad._prepend_bos_id = None

    # 길이가 뒤섞인 3개 프롬프트 (len 5, len 2, len 4)
    prompts = ["a b c d e", "x y", "p q r s"]
    res = ad.generate_batch(prompts, max_new_tokens=8, batch_size=3)
    assert observed["padding_side_during_gen"] == "left"
    assert observed["left_padded_ok"] is True
    assert ad.tok.padding_side == "right"  # 완료 후 원복
    assert [r.prompt_tokens for r in res] == [5, 2, 4]
    assert [r.text for r in res] == ["105", "102", "104"]


def test_p3_flare_query_iter_retgen_zone_m_and_ircot_gates():
    """Patch P-3a/b/c: FLARE 원 질문 보존, Iter-RetGen Zone M 고정 R_max 반복, IRCoT 다중라운드 게이트."""
    paras = _make_synth_archive(24)
    ntok_arr = [60] * 24
    captured_queries = []

    def _txt_ret(q, valid_mask):
        captured_queries.append(q)
        return np.where(valid_mask, np.linspace(0.1, 1.0, len(paras)), -1e9)

    # P-3a: FLARE-Direct 에서 masked_q 가 2단어 이상 일반어("is located")여도 원 질문 엔티티 유지 확인
    def _flare_resp(prompt: str, max_new: int, ret_probs: bool):
        if "Next sentence:" in prompt and ret_probs:
            toks = ["It", " is", " located", " in", " XYZ."]
            probs = [0.9, 0.9, 0.9, 0.9, 0.05]  # XYZ 만 저신뢰 -> masked_q="It is located in"
            return BA.GenResult("".join(toks), 200, 5, 0.001, False, 28.0, [1, 2, 3, 4, 5], probs, toks)
        if "Next sentence:" in prompt:
            return BA.GenResult("It is in Norlandia. So the answer is: Norlandia.", 200, 8, 0.001, False, 28.0)
        return BA.GenResult('{"source":"P0001","fact":"f"}], "answer":"Norlandia", "citations":["P0001"]}', 250, 15, 0.001, False, 35.0)

    ad_f = BA.MockBackboneAdapter(_flare_resp)
    inp_f = E.InferenceInput(qid="p3a", question="Where is Lake Alder?")
    T1.run_flare_direct_2k(inp_f, paras, ntok_arr, [0, 1, 2], ad_f, _txt_ret, W=512, R_max=3, theta=0.4, k_step=2)
    assert captured_queries and "Where is Lake Alder?" in captured_queries[0]

    # P-3b: Iter-RetGen Zone M 은 Round 1/2 동답이어도 합성 status 로 2라운드 조기 종료하지 않고 R_max=3 완주
    def _same_ans_resp(prompt: str, max_new: int, ret_probs: bool):
        return BA.GenResult('{"source":"P0001","fact":"f"}], "answer":"SameAns", "citations":["P0001"]}', 250, 15, 0.001, False, 35.0)

    ad_i = BA.MockBackboneAdapter(_same_ans_resp)
    r_it = T1.run_iter_retgen(inp_f, paras, ntok_arr, [0, 1, 2], ad_i, _txt_ret, regime="2k", W=512, R_max=3, k_step=2, zone="M")
    assert r_it["rounds_used"] == 3

    # P-3c: IRCoT 다중라운드 발화 미달(avg_rounds=1.0 < 1.5) 시 잠금 게이트 거부 확인
    locked_fail = T1.lock_track1_hyperparams(
        {"ircot_2k": [{"k_step": 3, "parse_ok_rate": 0.99, "avg_rounds": 1.0, "ans_f1": 40.0}]},
        min_parse_ok=0.98, min_avg_rounds=1.5,
    )
    assert locked_fail["go"] is False and locked_fail["algorithms"]["ircot_2k"]["gate_passed"] is False


def test_p4_bos_prepend_guard_for_ministral_like_tokenizer():
    """Patch P-4: tokenize=True 시 선두 BOS(id=1)가 붙지만 tokenize=False 재토크나이징 시 누락되는 백본 방어."""
    class _MockMinistralTok:
        chat_template = "dummy"
        bos_token_id = 1
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            if tokenize:
                return [1, 10, 20, 30]
            return "[INST] x [/INST]"
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [10, 20, 30]}

    tok = _MockMinistralTok()
    bos_id = BA.detect_missing_bos_id(tok)
    assert bos_id == 1
    assert BA.encode_with_bos_guard(tok, "[INST] x [/INST]", bos_id) == [1, 10, 20, 30]
    # 이미 BOS 가 붙어 반환되는 경우 중복 부착 금지
    tok_has_bos = type("_HasBos", (), {"__call__": lambda self, t, add_special_tokens=False: {"input_ids": [1, 10, 20]}})()
    assert BA.encode_with_bos_guard(tok_has_bos, "abc", 1) == [1, 10, 20]


# ------------------------------ Patch R-1 ~ R-5 회귀 테스트 (#303/#304) ------------------------------
def test_r1_resolve_archive_path_legacy_d_to_e():
    """Patch R-1: 레거시 드라이브 접두어 -> E_ARCHIVE_RO 치환 및 실제 봉인 P2/Exp3 체크포인트 실존 확인."""
    p2_cfg = E.jload(E.resolve_archive_path(E.P2_WORK + "/tune/locked_p2_config.json", must_exist=True))
    p2_raw = str(p2_cfg["minilm_16k"]["ckpt"])
    assert p2_raw.startswith("D" + ":/"), "원본 JSON 은 레거시 접두어 경로여야 테스트 의미 있음"
    p2_res = E.resolve_archive_path(p2_raw, must_exist=True)
    assert p2_res.startswith(E.E_ARCHIVE_RO) and os.path.exists(p2_res)

    # 역슬래시 경로 치환도 검증
    p2_bs = E.resolve_archive_path(p2_raw.replace("/", "\\"), must_exist=True)
    assert p2_bs == p2_res

    exp3_cfg = E.jload(E.resolve_archive_path(E.S3P4_WORK + "/tune/locked_exp3_config.json", must_exist=True))
    exp3_res = E.resolve_archive_path(str(exp3_cfg["ckpt_path"]), must_exist=True)
    assert exp3_res.startswith(E.E_ARCHIVE_RO) and os.path.exists(exp3_res)


def test_r4a_wm32k_backbone_repacking_preserves_order_and_budget():
    """Patch R-4a: 기봉인 4홉 MDR wm32k 순위 리스트의 백본별 ntok_arr 재패킹 정합 검증."""
    import s4_eval_scoring as EV
    sealed = EV.load_sealed_mdr_ranked_pools("hold")
    assert len(sealed) == 600 and len(sealed[0]) >= 50
    ntok_fake = [140] * 10000
    p2k, t2k = EV.repack_ranked_pool_for_backbone(sealed[0], ntok_fake, budget=2048)
    assert t2k <= 2048 and len(p2k) == 14
    assert p2k == sealed[0][:14]  # 4홉 MDR 빔 선두 순서 100% 보존


def test_r4b_frozen_minilm_single_sequence_vs_mdr_pair_branch():
    """Patch R-4b: ckpt_path=None (frozen all-MiniLM-L6-v2) 는 단일 시퀀스, ckpt_path!=None 은 2-세그먼트 분기."""
    import s4_eval_scoring as EV
    calls = []

    class _StubRet(EV.DenseMiniLMRetriever):
        def __init__(self, is_mdr: bool):
            self.is_mdr_trained = is_mdr
        def encode_texts(self, texts, max_len=256, bs=128):
            calls.append(("single", texts[0]))
            return torch.ones((1, 4))
        def encode_query_pair(self, question, ev_pairs):
            calls.append(("pair", question, len(ev_pairs)))
            return torch.ones(4)

    r_frozen = _StubRet(is_mdr=False)
    r_mdr = _StubRet(is_mdr=True)
    r_frozen.encode_query_for_retriever("Q1", [("T1", "body1")])
    r_mdr.encode_query_for_retriever("Q1", [("T1", "body1")])
    assert calls[0][0] == "single" and "T1" in calls[0][1]
    assert calls[1] == ("pair", "Q1", 1)


def test_r5a_and_r5b_in_32k_subset_and_smoke_lock_isolation(tmp_path):
    """Patch R-5a/b: in_32k_subset 그대로 준수 & --smoke(n=2) 가 정식 G1 금고를 열지 못하도록 차단."""
    import s4_run_track3 as RT3
    assert RT3.SMOKE_T3_PATH != RT3.LOCKED_T3_PATH

    # R-5a: in_32k_subset 플래그 정확 추출
    fake_qs = [{"qid": f"q{i}", "in_32k_subset": (i % 3 == 0)} for i in range(12)]
    assert RT3._manifest_32k_indices(fake_qs) == [0, 3, 6, 9]

    # R-5b: tune_n=2 (smoke) 잠금 파일로는 blind_holdout 개봉 금지 (PermissionError)
    smoke_cfg = tmp_path / "smoke.json"
    E.jdump({"go": True, "tune_n": 2}, str(smoke_cfg))
    with pytest.raises(PermissionError):
        RT3._assert_valid_t3_lock_for_holdout(str(smoke_cfg))

    # tune_n=100, go=True 정식 잠금 파일만 통과
    full_cfg = tmp_path / "locked.json"
    E.jdump({"go": True, "tune_n": 100}, str(full_cfg))
    ok_cfg = RT3._assert_valid_t3_lock_for_holdout(str(full_cfg))
    assert ok_cfg["go"] is True and ok_cfg["tune_n"] == 100


def test_r6_idempotent_lora_wrapping_and_double_attach_cache(tmp_path, monkeypatch):
    """Patch R-6: 동일 모델 인스턴스에 2회 연속 LoRA 래핑 및 attach_sealed_qwen3_exp3_rbs 2회 연속 호출 멱등 검증."""
    cfg, w1 = PHI4.build_tiny_phi3_for_cpu_test(num_hidden_layers=16, hidden_size=64, seed=E.SEED)
    n_mods_1 = len(w1.lora_modules)
    ids = torch.randint(1, 200, (2, 10), dtype=torch.long)
    mask = torch.ones_like(ids)
    w1.set_lora_enabled(False)
    with torch.no_grad():
        base_logits = w1.model(input_ids=ids, attention_mask=mask, use_cache=False).logits.clone()

    # 1) 동일 모델 인스턴스에 Phi4SplitPrefixLoRA 2회차 재래핑 -> 크래시 0 & 모듈 수 불변 & LoRA OFF == 0.0
    w2 = PHI4.Phi4SplitPrefixLoRA(w1.model, target_layer=w1.target_layer, num_lora_blocks=12, r=4, alpha=8.0)
    assert len(w2.lora_modules) == n_mods_1
    assert PHI4.verify_lora_off_lossless(w2, ids, mask, baseline_logits=base_logits)["max_abs_diff"] == 0.0

    # 2) attach_sealed_qwen3_exp3_rbs 2회 연속 호출(2wiki -> hotpot 시뮬레이션) -> 캐시 반환 & AssertionError 0
    fake_ckpt = tmp_path / "fake_rbs.pt"
    d_in = cfg.hidden_size
    fake_head = PHI4.DualHead(
        torch.zeros(d_in), torch.ones(d_in), torch.zeros(d_in), torch.ones(d_in),
        d_in=d_in, d_h=1024, d_out=512, seed=E.SEED,
    )
    torch.save({
        "cfg": {"r": 4, "alpha": 8.0},
        "target_layer": w2.target_layer,
        "lora_sd": w2.lora_state_dict(),
        "head_sd": fake_head.state_dict(),
    }, str(fake_ckpt))
    fake_cfg = tmp_path / "locked_exp3.json"
    E.jdump({"ckpt_path": str(fake_ckpt), "best_tau": 0.05, "best_beta_q0": 0.5}, str(fake_cfg))

    monkeypatch.setattr(PHI4, "QWEN3_TARGET_PROJS", PHI4.PHI4_TARGET_PROJS)
    monkeypatch.setattr(E, "resolve_archive_path", lambda p, must_exist=True: str(fake_cfg) if "locked_exp3" in str(p) else str(p))

    stub_adapter = type("_StubAd", (), {"model": w2.model})()
    res1 = PHI4.attach_sealed_qwen3_exp3_rbs(stub_adapter)
    res1[0].set_lora_enabled(True)  # 1회차 후 ON 상태여도 2회차 반환 시 OFF 복원 확인
    res2 = PHI4.attach_sealed_qwen3_exp3_rbs(stub_adapter)
    assert res1[0] is res2[0] and res1[1] is res2[1]
    assert res2[0]._lora_enabled is False
    assert PHI4.verify_lora_off_lossless(res2[0], ids, mask, baseline_logits=base_logits)["max_abs_diff"] == 0.0


def test_batch_vs_single_exact_equivalence_p4_p3_and_track1():
    """#319 배치(bs=8/4) 대 단건(bs=1) 완전 동치 검증: P4-Gen, P3-Gen, RECOMP, CRAG, Iter-RetGen(2K/Native), IRCoT(2K/Native)."""
    import re as _re
    import s4_run_track1 as RT1
    import s4_run_track2 as RT2
    import s4_run_track3 as RT3
    assert RT1.CHUNK_SIZE == 32 and RT2.CHUNK_SIZE == 32 and RT3.CHUNK_SIZE == 32

    paras = _make_synth_archive(40)
    n_items = 10
    inputs = [P4G.InferenceInput(qid=f"eq_q{i}", question=f"Find linked year for ItemTag_{i} and Entity_{i}?") for i in range(n_items)]
    init_pools = [[(i * 3 + k) % 40 for k in range(4)] for i in range(n_items)]
    top30_pools = [[(i + k) % 40 for k in range(30)] for i in range(n_items)]

    def _item_idx_from_prompt(prompt: str) -> int:
        m = _re.search(r"ItemTag_(\d+)", prompt)
        return int(m.group(1)) if m else 0

    def _det_responder(prompt: str, max_new: int, ret_probs: bool):
        idx = _item_idx_from_prompt(prompt)
        # 1) CRAG 관련성 평가 (경량 ID JSON)
        if "Classify each passage" in prompt:
            # 짝수 문항은 CORRECT 2건 확보(1라운드 종료), 홀수 문항은 AMBIGUOUS(2라운드 재작성 발화)
            if idx % 2 == 0:
                txt = '"P0001", "P0002"], "ambiguous": []}'
            else:
                txt = '], "ambiguous": ["P0001"]}'
            return BA.GenResult(txt, 380, 12, 0.001, False, 53.0)
        # 2) CRAG 질의 재작성
        if "Rewrite a concise search query" in prompt:
            return BA.GenResult(f'Entity_{idx + 5} missing year"}}', 140, 7, 0.001, False, 19.0)
        # 3) IRCoT CoT 스텝 생성 (문항별로 서로 다른 라운드에서 조기 종료 유도)
        if "Reasoning step" in prompt and "Generate ONE concise next reasoning sentence" in prompt:
            m_st = _re.findall(r"Reasoning step (\d+):", prompt)
            cur_r = int(m_st[-1]) if m_st else 1
            stop_at = (idx % 3) + 1  # 1, 2, 3 라운드에 분산 종료
            if cur_r >= stop_at:
                return BA.GenResult(f"Entity_{idx} year resolved. So the answer is: {1800 + idx}.", 420, 12, 0.001, False, 58.0)
            return BA.GenResult(f"Entity_{idx} leads to Entity_{(idx + cur_r) % 40} in step {cur_r}.", 420, 11, 0.001, False, 58.0)
        # 4) Stage-A Audit (P4/P3): 문항별 비균일 종료(idx%3==0 -> R1 종료, ==1 -> R2 종료, ==2 -> R3+ 진행)
        if "Audit JSON:" in prompt:
            has_r2_plus = f"ans_{idx}_v2" in prompt
            if (idx % 3 == 0) or (idx % 3 == 1 and has_r2_plus):
                txt = (
                    '{"source": "P0001", "fact": "Verified link."}], '
                    '"verified_sources": ["P0001"], "missing_link": "none", "missing_query": "", "chain_closed": true}'
                )
            else:
                txt = (
                    '{"source": "P0001", "fact": "Partial link."}], '
                    f'"verified_sources": ["P0001"], "missing_link": "Need hop for {idx}", "missing_query": "Entity_{(idx + 7) % 40}", "chain_closed": false}}'
                )
            return BA.GenResult(txt, 310, 32, 0.001, False, 43.0)
        # 5) QA 독해 (P4/P3/Iter-RetGen/RECOMP/CRAG/IRCoT 최종)
        has_note_or_more = ("Verified Intermediate Facts:" in prompt) or (f"Entity_{(idx + 7) % 40}" in prompt)
        ans_tok = f"ans_{idx}_v2" if has_note_or_more else f"ans_{idx}_v1"
        status_tok = "SUFFICIENT" if has_note_or_more else "NEED_MORE"
        cites = '["P0001", "P0002"]' if has_note_or_more else '["P0001"]'
        txt = f'{{"source": "P0001", "fact": "Fact for {idx}."}}], "answer": "{ans_tok}", "citations": {cites}, "status": "{status_tok}"}}'
        return BA.GenResult(txt, 560, 28, 0.001, False, 78.0)

    ad_b = BA.MockBackboneAdapter(_det_responder)
    ad_s = BA.MockBackboneAdapter(_det_responder)
    ntok_arr = ad_b.passage_token_lengths(paras)

    def _p4_ret(anchor_idxs, mq, dense_mode, valid_new):
        base = np.linspace(1.0, 0.1, len(paras))
        shift = (sum(ord(c) for c in str(mq)) % 7) * 0.03
        return base + shift, np.linspace(0.2, 1.2, len(paras))

    def _txt_ret(q, valid_mask):
        shift = (sum(ord(c) for c in str(q)) % 11) * 0.02
        sc = np.linspace(0.1, 2.0, len(paras)) + shift
        return np.where(valid_mask, sc, -1e9)

    def _sent_sc(q, sents):
        return np.linspace(1.0, 0.1, len(sents))

    # A) P4-Gen (+Note, R=4) 배치(bs=8) == 단건(bs=1) & P3-Gen (-Note, R=2, Shared R1) 배치(bs=8) == 단건(bs=1)
    p4_bat, r1_caches = P4G.run_episodes_batched(
        inputs, paras, ntok_arr, init_pools, ad_b, [_p4_ret] * n_items,
        mode="p4_gen", W=512, R_max=4, zone="G", batch_size=8, return_r1_cache=True,
    )
    p4_sng = [
        P4G.run_episode(inp, paras, ntok_arr, p1, ad_s, _p4_ret, mode="p4_gen", W=512, R_max=4, zone="G")
        for inp, p1 in zip(inputs, init_pools)
    ]
    p3_bat = P4G.run_episodes_batched(
        inputs, paras, ntok_arr, init_pools, ad_b, [_p4_ret] * n_items,
        mode="p3_gen", W=512, R_max=2, zone="G", batch_size=8, shared_r1_cache=r1_caches,
    )
    p3_sng = [
        P4G.run_episode(
            inp, paras, ntok_arr, p1, ad_s, _p4_ret, mode="p3_gen", W=512, R_max=2, zone="G",
            shared_pass1=e4["shared_pass1_cache"], shared_audit1=e4["shared_audit1_cache"],
        )
        for inp, p1, e4 in zip(inputs, init_pools, p4_sng)
    ]

    p4_keys = ("qid", "answer_pred", "citations", "adopted_round", "stopped_round", "stop_reason",
               "passage_tokens", "note_tokens", "pool_idxs", "opened_pool_idxs", "llm_calls")
    for rb, rs in zip(p4_bat, p4_sng):
        for k in p4_keys:
            assert rb[k] == rs[k], f"P4-Gen 불일치({k}): {rb[k]} != {rs[k]}"
        assert rb["r2_snapshot"]["answer_pred"] == rs["r2_snapshot"]["answer_pred"]
    for rb, rs in zip(p3_bat, p3_sng):
        for k in p4_keys:
            assert rb[k] == rs[k], f"P3-Gen 불일치({k}): {rb[k]} != {rs[k]}"
        assert rb["note_tokens"] == 0

    # B) Track 1 배치 함수 4종(RECOMP, CRAG, Iter-RetGen 2K/Native, IRCoT 2K/Native) == 단건 완전 일치
    t1_keys = ("qid", "answer_pred", "citations", "rounds_used", "passage_tokens", "state_tokens",
               "pool_idxs", "opened_pool_idxs", "llm_calls")
    pairs = [
        ("recomp",
         T1.run_recomp_extractive_batch(inputs, paras, top30_pools, ad_b, _sent_sc, W=512, batch_size=8),
         [T1.run_recomp_extractive_2k(inp, paras, t30, ad_s, _sent_sc, W=512) for inp, t30 in zip(inputs, top30_pools)]),
        ("crag",
         T1.run_crag_selective_batch(inputs, paras, ntok_arr, top30_pools, ad_b, _txt_ret, W=512, min_correct=2, batch_size=8),
         [T1.run_crag_selective_2k(inp, paras, ntok_arr, t30, ad_s, _txt_ret, W=512, min_correct=2) for inp, t30 in zip(inputs, top30_pools)]),
        ("iter_2k",
         T1.run_iter_retgen_batch(inputs, paras, ntok_arr, init_pools, ad_b, _txt_ret, regime="2k", W=512, R_max=3, batch_size=8),
         [T1.run_iter_retgen(inp, paras, ntok_arr, p1, ad_s, _txt_ret, regime="2k", W=512, R_max=3) for inp, p1 in zip(inputs, init_pools)]),
        ("iter_native",
         T1.run_iter_retgen_batch(inputs, paras, ntok_arr, init_pools, ad_b, _txt_ret, regime="native", W=512, R_max=3, batch_size=4),
         [T1.run_iter_retgen(inp, paras, ntok_arr, p1, ad_s, _txt_ret, regime="native", W=512, R_max=3) for inp, p1 in zip(inputs, init_pools)]),
        ("ircot_2k",
         T1.run_ircot_batch(inputs, paras, ntok_arr, init_pools, ad_b, _txt_ret, regime="2k", W=512, R_max=4, batch_size=8),
         [T1.run_ircot(inp, paras, ntok_arr, p1, ad_s, _txt_ret, regime="2k", W=512, R_max=4) for inp, p1 in zip(inputs, init_pools)]),
        ("ircot_native",
         T1.run_ircot_batch(inputs, paras, ntok_arr, init_pools, ad_b, _txt_ret, regime="native", W=512, R_max=4, batch_size=4),
         [T1.run_ircot(inp, paras, ntok_arr, p1, ad_s, _txt_ret, regime="native", W=512, R_max=4) for inp, p1 in zip(inputs, init_pools)]),
    ]
    for name, bat_list, sng_list in pairs:
        assert len(bat_list) == len(sng_list) == n_items
        for rb, rs in zip(bat_list, sng_list):
            for k in t1_keys:
                assert rb[k] == rs[k], f"{name} 불일치({k}): {rb[k]} != {rs[k]}"


def test_track1_328_recomp_crag_flare_fixes():
    """#328 4대 외과적 수정 회귀 검증:
    1) sentence_cosine_scores -> encode_query_for_retriever 경유
    2) RECOMP-2K: MDR 순위 사전확률 + top30[:6] top-2 문장 브리지 시드 보존
    3) CRAG-2K: 최대 5문단/<=900t 소배치, ID 경량 JSON + 절단 정규식 폴백, CORRECT 원문 보존
    4) FLARE-Direct: rounds_used = max(r, 1 + retrievals_done) 및 lock_track1_hyperparams(FLARE>=1.25 vs IRCoT>=1.50)
    """
    import s4_eval_scoring as EV

    # 1) sentence_cosine_scores 가 encode_query_for_retriever(question, []) 를 경유하는지 검증
    q_calls = []

    class _StubSentRet(EV.DenseMiniLMRetriever):
        def __init__(self):
            self.is_mdr_trained = True
        def encode_query_for_retriever(self, question, ev_pairs=()):
            q_calls.append((question, list(ev_pairs)))
            return torch.ones(4)
        def encode_texts(self, texts, max_len=256, bs=128):
            return torch.ones((len(texts), 4))

    sret = _StubSentRet()
    sc_out = sret.sentence_cosine_scores("Who linked A to B?", ["S1.", "S2."])
    assert len(sc_out) == 2 and q_calls == [("Who linked A to B?", [])]

    # 2) RECOMP-2K: top30[:6] 의 raw 코사인 점수가 낮아도 브리지 시드(상위 6문단 각 top-2 문장)가 최종 풀에 보존
    paras = [
        {"title": f"Bridge_{i}", "text": f"Bridge_{i} first sentence connects hop {i}. Bridge_{i} second sentence adds clue {i}. Bridge_{i} third extra sentence."}
        for i in range(20)
    ]
    ad_recomp = BA.MockBackboneAdapter(
        lambda p, m, r: BA.GenResult('{"source":"P0001","fact":"f"}], "answer":"ok", "citations":["P0001"]}', 400, 15, 0.001, False, 56.0)
    )
    inp = P4G.InferenceInput(qid="r328", question="Multi-hop bridge question?")
    # 의도적으로 뒤쪽 문단(10..19)에 높은 raw 점수를 부여해도 top30[:6] 시드가 모두 보존되어야 함
    def _biased_scorer(q, sents):
        return np.linspace(0.1, 1.0, len(sents))
    rec_recomp = T1.run_recomp_extractive_2k(inp, paras, list(range(20)), ad_recomp, _biased_scorer, W=2048)
    for pi_seed in range(6):
        assert pi_seed in rec_recomp["pool_idxs"], f"RECOMP 상위 6 MDR 시드 누락: {pi_seed}"

    # 3) CRAG-2K: 절단 JSON 정규식 폴백 + 소배치 최대 5문단 + CORRECT 원문 보존
    c_ids, a_ids = T1._parse_crag_id_lists(
        '{"correct": [', '"P0001", "P0003"], "ambiguous": ["P0002", "P0004"', {"P0001": 10, "P0002": 11, "P0003": 12, "P0004": 13}
    )
    assert c_ids == [10, 12] and a_ids == [11, 13]

    eval_batch_sizes = []
    final_qa_prompts = []

    def _crag_resp(prompt: str, max_new: int, ret_probs: bool):
        if "Classify each passage" in prompt:
            import re as _re
            pids_in_call = _re.findall(r"\[P\d{4}\]", prompt)
            eval_batch_sizes.append(len(pids_in_call))
            assert max_new == 128
            # 첫 소배치에서 P0001 만 correct -> min_correct=2 미달 -> Round 2 재작성 발화
            if "Bridge_0" in prompt:
                return BA.GenResult('"P0001"], "ambiguous": ["P0002"]}', 300, 10, 0.001, False, 42.0)
            return BA.GenResult('], "ambiguous": []}', 300, 6, 0.001, False, 42.0)
        if "Rewrite a concise search query" in prompt:
            return BA.GenResult('Bridge_15 clue"}', 120, 6, 0.001, False, 16.0)
        final_qa_prompts.append(prompt)
        return BA.GenResult('{"source":"P0001","fact":"f"}], "answer":"ok", "citations":["P0001"]}', 400, 15, 0.001, False, 56.0)

    ad_crag = BA.MockBackboneAdapter(_crag_resp)
    ntok_arr = ad_crag.passage_token_lengths(paras)
    rec_crag = T1.run_crag_selective_2k(
        inp, paras, ntok_arr, list(range(12)), ad_crag,
        lambda q, mask: np.where(mask, np.linspace(0.1, 2.0, len(paras)), -1e9),
        W=2048, min_correct=2,
    )
    assert eval_batch_sizes and max(eval_batch_sizes) <= 5
    assert rec_crag["rounds_used"] == 2
    assert 0 in rec_crag["pool_idxs"] and 1 in rec_crag["pool_idxs"]  # CORRECT + top10 AMBIGUOUS 보존
    assert "Bridge_0 third extra sentence." in final_qa_prompts[0]  # CORRECT 원문 전체 보존

    # 4) FLARE-Direct: r=1 에서 1회 재검색 후 즉시 종료 시 rounds_used == 2 (1 + retrievals_done)
    def _flare_resp_1step(prompt: str, max_new: int, ret_probs: bool):
        if "Next sentence:" in prompt and ret_probs:
            toks = ["Bridge", " is", " XYZ."]
            probs = [0.9, 0.9, 0.05]
            return BA.GenResult("".join(toks), 200, 3, 0.001, False, 28.0, [1, 2, 3], probs, toks)
        if "Next sentence:" in prompt:
            return BA.GenResult("Done. So the answer is: ok.", 200, 6, 0.001, False, 28.0)
        return BA.GenResult('{"source":"P0001","fact":"f"}], "answer":"ok", "citations":["P0001"]}', 250, 15, 0.001, False, 35.0)

    ad_fl = BA.MockBackboneAdapter(_flare_resp_1step)
    rec_fl = T1.run_flare_direct_2k(
        inp, paras, ntok_arr, [0, 1, 2], ad_fl,
        lambda q, mask: np.where(mask, np.linspace(0.1, 1.0, len(paras)), -1e9),
        W=512, R_max=4, theta=0.4, k_step=2,
    )
    assert rec_fl["rounds_used"] == 2

    # lock_track1_hyperparams: FLARE >= 1.25 통과, FLARE < 1.25 거부, IRCoT < 1.50 거부
    lk_ok = T1.lock_track1_hyperparams({
        "flare_direct_2k": [{"theta": 0.6, "parse_ok_rate": 1.0, "avg_rounds": 1.45, "ans_f1": 56.67}],
        "ircot_2k": [{"k_step": 3, "parse_ok_rate": 1.0, "avg_rounds": 1.85, "ans_f1": 55.97}],
    })
    assert lk_ok["go"] is True and lk_ok["algorithms"]["flare_direct_2k"]["gate_passed"] is True
    lk_fl_fail = T1.lock_track1_hyperparams({
        "flare_direct_2k": [{"theta": 0.2, "parse_ok_rate": 1.0, "avg_rounds": 1.10, "ans_f1": 50.0}],
    })
    assert lk_fl_fail["go"] is False and lk_fl_fail["algorithms"]["flare_direct_2k"]["gate_passed"] is False
    lk_ir_fail = T1.lock_track1_hyperparams({
        "ircot_2k": [{"k_step": 3, "parse_ok_rate": 1.0, "avg_rounds": 1.45, "ans_f1": 55.0}],
    })
    assert lk_ir_fail["go"] is False and lk_ir_fail["algorithms"]["ircot_2k"]["gate_passed"] is False


def test_hotfix_347_sdpa_non_contiguous_attn_mask_and_idempotent():
    """#347 핫픽스 회귀 검증: non-contiguous 4D attn_mask SDPA 호출 무손실 통과 및 패치 멱등성."""
    import torch.nn.functional as F

    BA.ensure_sdpa_contiguous_mask_patch()
    wrapped_fn = F.scaled_dot_product_attention
    assert getattr(wrapped_fn, "_s4_contig_wrapped", False) is True
    # 2회차 호출 시 중복 래핑 금지(멱등성)
    BA.ensure_sdpa_contiguous_mask_patch()
    assert F.scaled_dot_product_attention is wrapped_fn

    torch.manual_seed(0)
    q = torch.randn(2, 4, 5, 16)
    k = torch.randn(2, 4, 7, 16)
    v = torch.randn(2, 4, 7, 16)
    # transformers sdpa_attention 의 슬라이스 + transpose 로 last-dim non-contiguous 4D mask 생성
    base_mask = torch.zeros(2, 1, 10, 10)
    non_contig_slice = base_mask[:, :, :5, :7]
    non_contig_transposed = torch.zeros(2, 1, 7, 5).transpose(-1, -2)
    assert not non_contig_slice.is_contiguous()
    assert not non_contig_transposed.is_contiguous() and non_contig_transposed.stride(-1) != 1

    out1 = F.scaled_dot_product_attention(q, k, v, attn_mask=non_contig_slice)
    out2 = F.scaled_dot_product_attention(q, k, v, attn_mask=non_contig_transposed)
    out_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=non_contig_transposed.contiguous())
    assert out1.shape == (2, 4, 5, 16)
    assert torch.allclose(out2, out_ref, atol=1e-6)






