"""Sprint 3 Phase 2 (unified_lora_s3_p2) 공용 환경·경로·유틸 (SPRINT3_P2_SPEC.ko.md §3.1, §5).

독립 작성 모듈: latent_working_memory_s1/env_setup.py 를 절대 임포트하지 않는다.
- Windows WDDM 공유메모리 스와핑 방지: PYTORCH_CUDA_ALLOC_CONF 제거 및 expandable_segments 미설정 단언.
- sys.path 우선순위: [0]=CODE_DIR, [1]=active_rule_induction/cache/deps, 뒤쪽 append=cache/deps, data/official, S2/S3P1 코드.
- 기존 S1/S2/S3P1 자산은 읽기 전용으로만 참조한다.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
assert "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), \
    "PYTORCH_CUDA_ALLOC_CONF 에 expandable_segments 가 남아 있음"

D_ROOT = os.environ.get("SLPM_ARCHIVE_ROOT", "./data").replace("\\", "/").rstrip("/")
WORK_D = D_ROOT + "/unified_lora_s3_p2"
DATA_DIR = WORK_D + "/data"
CKPT_DIR = WORK_D + "/ckpts"
CACHE_DIR = WORK_D + "/cache"
TUNE_DIR = WORK_D + "/tune"
FINAL_DIR = WORK_D + "/final"
RAW_DIR = WORK_D + "/raw"
LOG_DIR = WORK_D + "/logs"

for _sub in (
    DATA_DIR, CKPT_DIR, CACHE_DIR,
    CACHE_DIR + "/hf", CACHE_DIR + "/tmp", CACHE_DIR + "/cuda",
    TUNE_DIR, FINAL_DIR, RAW_DIR, LOG_DIR,
):
    os.makedirs(_sub, exist_ok=True)

os.environ["HF_HOME"] = CACHE_DIR + "/hf"
os.environ["TMP"] = CACHE_DIR + "/tmp"
os.environ["TEMP"] = CACHE_DIR + "/tmp"
os.environ["CUDA_CACHE_PATH"] = CACHE_DIR + "/cuda"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
S2_CODE_DIR = os.path.abspath(CODE_DIR + "/../working_memory_s2").replace("\\", "/")
S3P1_CODE_DIR = os.path.abspath(CODE_DIR + "/../working_memory_s3_p1").replace("\\", "/")

_P1 = D_ROOT + "/active_rule_induction/cache/deps"
_P2 = D_ROOT + "/cache/deps"
_P3 = D_ROOT + "/data/official"

if sys.path and sys.path[0].replace("\\", "/") != CODE_DIR:
    sys.path.insert(0, CODE_DIR)
elif not sys.path:
    sys.path.append(CODE_DIR)

if _P1 in sys.path:
    sys.path.remove(_P1)
sys.path.insert(1, _P1)

for _p in (_P2, _P3, S2_CODE_DIR, S3P1_CODE_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

SEED = 20261207
SCALES = ("32k", "256k", "1m")
KV_MIB_PER_1K_TOKENS = 144.0
HIDDEN_STATE_CONVENTION = "hidden_states[0]=embedding output, hidden_states[24]=layers[23] output, hidden_states[36]=after final RMSNorm"

DATA_JSONL = D_ROOT + "/data/musique_ans_v1.0_train.jsonl"
QWEN_DIR = D_ROOT + "/active_rule_induction/model"
MINILM_DIR = D_ROOT + "/trip_learned_state_conflict_pilot/weights"

S1_WORK = D_ROOT + "/latent_working_memory_s1"
S1_SPLITS = S1_WORK + "/splits"
S1_PRIVATE = S1_SPLITS + "/private"
S1_MINILM_CKPT = S1_WORK + "/results/s1/heads/minilm_best.pt"
S2_WORK = D_ROOT + "/working_memory_s2"
S3P1_WORK = D_ROOT + "/working_memory_s3_p1"

DEMO_IDS = [
    "2hop__327458_5303", "2hop__143788_711500", "2hop__19783_91789", "2hop__18305_16154",
    "2hop__160132_776275", "2hop__127614_34874", "2hop__146310_16101", "2hop__129332_53573",
]


def norm_text(s):
    """소문자, 영숫자 외 공백화, 공백 축약 (S1/S2/S3P1 동일 규약)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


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


def write_jsonl(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rows():
    with open(DATA_JSONL, encoding="utf8") as f:
        return [json.loads(line) for line in f]


def log(msg, name="p2"):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    try:
        with open(LOG_DIR + "/" + name + ".log", "a", encoding="utf8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def passage_block(title, text):
    return title + "\n" + text


def hop_chain(row):
    return [s["paragraph_support_idx"] for s in row["question_decomposition"]]


def get_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(QWEN_DIR + "/tokenizer.json")


def count_tokens(tok, texts, bs=2048):
    out = []
    if hasattr(tok, "encode_batch"):
        for i in range(0, len(texts), bs):
            out.extend(len(e.ids) for e in tok.encode_batch(texts[i:i + bs]))
    else:
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], add_special_tokens=False)
            out.extend(len(x) for x in enc["input_ids"])
    return out


def token_len(tok, text):
    if hasattr(tok, "encode"):
        e = tok.encode(text)
        return len(e.ids) if hasattr(e, "ids") else len(e)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def gpu_memory_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def gpu_compute_procs():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"], text=True)
        return [l for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return ["nvidia-smi 실패"]
