"""Sprint 2 공용 환경·경로·유틸 (SPRINT2_SPEC.ko.md v1.1 §2).

모든 Sprint 2 스크립트 최상단에서 `import env_setup` 하면 경로 우선순위와 오프라인 환경 변수가 설정된다.
- Sprint 1 자산(splits, minilm_best.pt) 및 Qwen3-4B 모델은 읽기 전용으로만 참조한다.
- 결과·원응답·캐시·로그는 ${SLPM_ARCHIVE_ROOT:-./data}/working_memory_s2/ 아래에 기록한다.
"""
import os
import sys

D_ROOT = os.environ.get("SLPM_ARCHIVE_ROOT", "./data").replace("\\", "/").rstrip("/")
WORK_D = D_ROOT + "/working_memory_s2"
S1_WORK = D_ROOT + "/latent_working_memory_s1"
S1_SPLITS = S1_WORK + "/splits"
S1_PRIVATE = S1_SPLITS + "/private"
S1_MINILM_CKPT = S1_WORK + "/results/s1/heads/minilm_best.pt"
QWEN_DIR = D_ROOT + "/active_rule_induction/model"
MINILM_DIR = D_ROOT + "/trip_learned_state_conflict_pilot/weights"
CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")

for _sub in ("cache", "cache/hf", "cache/tmp", "cache/cuda", "tune", "final", "logs"):
    os.makedirs(WORK_D + "/" + _sub, exist_ok=True)

os.environ["HF_HOME"] = WORK_D + "/cache/hf"
os.environ["TMP"] = WORK_D + "/cache/tmp"
os.environ["TEMP"] = WORK_D + "/cache/tmp"
os.environ["CUDA_CACHE_PATH"] = WORK_D + "/cache/cuda"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
SCALES = ("32k", "256k", "1m")
SMOKE = os.environ.get("S2_SMOKE", "0") == "1"
RESULTS = WORK_D + ("/smoke" if SMOKE else "")
TUNE_DIR = RESULTS + "/tune"
FINAL_DIR = RESULTS + "/final"
os.makedirs(TUNE_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)


def norm_text(s):
    """정규화: 소문자, 영숫자 외 공백화, 공백 축약."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def para_hash(title, text):
    """정규화 문단 텍스트 해시: sha256(norm(title + '\\n' + text))[:24]."""
    return hashlib.sha256(norm_text(title + "\n" + text).encode("utf-8")).hexdigest()[:24]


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


def log(msg, name="s2"):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    try:
        with open(WORK_D + "/logs/" + name + ".log", "a", encoding="utf8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def get_tokenizer():
    """CPU에서 Qwen3 토크나이저를 단독 적재."""
    from tokenizers import Tokenizer
    return Tokenizer.from_file(QWEN_DIR + "/tokenizer.json")


def token_len(tok, text):
    """HuggingFace AutoTokenizer와 tokenizers.Tokenizer 모두 호환되는 토큰 길이 계산."""
    enc = tok.encode(text, add_special_tokens=False) if hasattr(tok, "vocab_size") else tok.encode(text)
    return len(enc.ids) if hasattr(enc, "ids") else len(enc)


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
