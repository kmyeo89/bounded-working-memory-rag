"""Sprint 1 공용 환경·경로·유틸 (SPRINT1_SPEC.ko.md v1.1 §2).

모든 스크립트 최상단에서 `import env_setup` 하면 경로 우선순위와 오프라인 환경 변수가 설정된다.
- `.venv`의 torch 2.7.1+cu128 / numpy 1.26.4를 덮어쓰지 않도록 `cache/deps`는 append 한다.
- tokenizers 0.22.2 / huggingface_hub 0.36.2는 active_rule_induction deps를 insert(1)로 선행시킨다.
"""
import os
import sys

D_ROOT = os.environ.get("SLPM_ARCHIVE_ROOT", "./data").replace("\\", "/").rstrip("/")
WORK_D = D_ROOT + "/latent_working_memory_s1"
CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")

for _sub in ("cache", "cache/hf", "cache/tmp", "cache/cuda", "splits", "splits/private", "features",
             "results", "logs"):
    os.makedirs(WORK_D + "/" + _sub, exist_ok=True)

os.environ["HF_HOME"] = WORK_D + "/cache/hf"
os.environ["TMP"] = WORK_D + "/cache/tmp"
os.environ["TEMP"] = WORK_D + "/cache/tmp"
os.environ["CUDA_CACHE_PATH"] = WORK_D + "/cache/cuda"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_P1 = D_ROOT + "/active_rule_induction/cache/deps"
_P2 = D_ROOT + "/cache/deps"
_P3 = D_ROOT + "/data/official"
if _P1 not in sys.path:
    sys.path.insert(1, _P1)
for _p in (_P2, _P3, CODE_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

import hashlib
import json
import re
import time

SEED = 20261207
DATA_JSONL = D_ROOT + "/data/musique_ans_v1.0_train.jsonl"
QWEN_DIR = D_ROOT + "/active_rule_induction/model"
MINILM_DIR = D_ROOT + "/trip_learned_state_conflict_pilot/weights"
SMOKE = os.environ.get("S1_SMOKE", "0") == "1"  # 스모크: 부분 표본 + 별도 smoke/ 출력 경로 (본 산출물 오염 방지)
SPLITS = WORK_D + "/splits"
PRIVATE = SPLITS + "/private"
FEATS = WORK_D + ("/smoke/features" if SMOKE else "/features")
RESULTS = WORK_D + ("/smoke/results" if SMOKE else "/results")
os.makedirs(FEATS, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)
LAYERS = (18, 24, 30, 36)
# hidden_states 색인 규약: 0=임베딩, 36=최종 norm 이후 출력 (HF output_hidden_states 규약)
HIDDEN_STATE_CONVENTION = "hidden_states[0]=embedding output, hidden_states[36]=after final RMSNorm"

DEMO_IDS = [
    "2hop__327458_5303", "2hop__143788_711500", "2hop__19783_91789", "2hop__18305_16154",
    "2hop__160132_776275", "2hop__127614_34874", "2hop__146310_16101", "2hop__129332_53573",
]


def norm_text(s):
    """정규화: 소문자, 영숫자 외 공백화, 공백 축약."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def para_hash(title, text):
    """정규화 문단 텍스트 해시: sha256(norm(title + '\\n' + text))[:24]."""
    return hashlib.sha256(norm_text(title + "\n" + text).encode("utf-8")).hexdigest()[:24]


def text_hash(s):
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()[:24]


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_rows():
    with open(DATA_JSONL, encoding="utf8") as f:
        return [json.loads(line) for line in f]


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, default=_json_default)


def jload(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def log(msg, name="run"):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    try:
        with open(WORK_D + "/logs/" + name + ".log", "a", encoding="utf8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def passage_block(title, text):
    """원문 블록 (BM25·MiniLM·4B 키 모두 동일한 title + text)."""
    return title + "\n" + text


def get_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(QWEN_DIR + "/tokenizer.json")


def count_tokens(tok, texts, bs=2048):
    out = []
    for i in range(0, len(texts), bs):
        out.extend(len(e.ids) for e in tok.encode_batch(texts[i:i + bs]))
    return out


def hop_chain(row):
    """질문의 정답 홉 체인(원 paragraphs의 idx 목록, 홉 순서)."""
    return [s["paragraph_support_idx"] for s in row["question_decomposition"]]


def gpu_memory_used_mib():
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def gpu_compute_procs():
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"], text=True)
        return [l for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return ["nvidia-smi 실패"]
