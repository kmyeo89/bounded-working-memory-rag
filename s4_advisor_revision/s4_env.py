"""Sprint 4 (advisor_revision_s4) 격리 환경·경로·임포트 무결성 모듈.

원칙:
- 모든 읽기/쓰기 작업은 SLPM_WORK_ROOT (기본값 ./work) 아래에 격리한다.
- 아카이브 루트(SLPM_ARCHIVE_ROOT, 기본값 ./data) 내 기봉인 30종은
  100% 읽기 전용(Write 0 bytes)으로만 참조한다.
- 외부 읽기 전용 아카이브 디렉터리는 절대 수정하지 않는다.
- PYTORCH_CUDA_ALLOC_CONF 제거(Windows WDDM 안전 규약).
- .venv 의 torch(+cu128)가 cache/deps 의 CPU-torch(2.15.0+cpu)에 가려지지 않도록 sys.path 우선순위를 강제한다.
"""
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import time

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
assert "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), (
    "PYTORCH_CUDA_ALLOC_CONF 에 expandable_segments 가 남아 있음"
)

SEED = 20261207
SCALES = ("32k", "256k", "1m")

S4_ROOT = os.environ.get("S4_ROOT", ".").replace("\\", "/").rstrip("/")
E_ARCHIVE_RO = os.environ.get(
    "SLPM_ARCHIVE_ROOT",
    os.environ.get("S4_E_ARCHIVE_RO", "./data"),
).replace("\\", "/").rstrip("/")
E_ROOT = E_ARCHIVE_RO

CODE_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
WORK_D = os.environ.get("SLPM_WORK_ROOT", S4_ROOT + "/work").replace("\\", "/").rstrip("/")

CACHE_DIR = WORK_D + "/cache"
HF_HOME_DIR = CACHE_DIR + "/hf"
TMP_DIR = CACHE_DIR + "/tmp"
CUDA_CACHE_DIR = CACHE_DIR + "/cuda"
MODELS_DIR = WORK_D + "/models"
DATA_DIR = WORK_D + "/data"
TUNE_DIR = WORK_D + "/tune"
RAW_DIR = WORK_D + "/raw"
FINAL_DIR = WORK_D + "/final"
CKPT_DIR = WORK_D + "/ckpts"
LOG_DIR = WORK_D + "/logs"

for _sub in (
    WORK_D, CACHE_DIR, HF_HOME_DIR, TMP_DIR, CUDA_CACHE_DIR,
    MODELS_DIR, DATA_DIR, TUNE_DIR, RAW_DIR, FINAL_DIR, CKPT_DIR, LOG_DIR,
):
    os.makedirs(_sub, exist_ok=True)

os.environ["HF_HOME"] = HF_HOME_DIR
os.environ["HF_DATASETS_CACHE"] = HF_HOME_DIR + "/datasets"
os.environ["TMP"] = TMP_DIR
os.environ["TEMP"] = TMP_DIR
os.environ["CUDA_CACHE_PATH"] = CUDA_CACHE_DIR
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if os.environ.get("S4_OFFLINE", "0") == "1":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def set_offline(enabled: bool = True) -> None:
    """오프라인 모드 토글 (평가 실행 시 True 권장)."""
    val = "1" if enabled else "0"
    os.environ["HF_HUB_OFFLINE"] = val
    os.environ["TRANSFORMERS_OFFLINE"] = val


# 읽기 전용 레거시 경로 (디렉터리 자동 생성 금지)
S3P4_WORK = E_ROOT + "/stepwise_reduce_s3_p4"
P3_WORK = E_ROOT + "/verify_re_retrieve_s3_p3"
P2_WORK = E_ROOT + "/unified_lora_s3_p2"
S1_WORK = E_ROOT + "/latent_working_memory_s1"
S1_SPLITS = S1_WORK + "/splits"
S1_PRIVATE = S1_SPLITS + "/private"
QWEN_DIR = E_ROOT + "/active_rule_induction/model"
MINILM_DIR = E_ROOT + "/trip_learned_state_conflict_pilot/weights"
DATA_JSONL = E_ROOT + "/data/musique_ans_v1.0_train.jsonl"
OFFICIAL_DATA_DIR = E_ROOT + "/data/official"

# 패키지 경로 우선순위 고정:
# 1) CODE_DIR (sys.path[0])
# 2) _P1: tokenizers 0.22.2 + huggingface_hub 0.36.2 (transformers 4.57.6 호환)
# 3) .venv\Lib\site-packages: torch 2.7.1+cu128, datasets 5.0.1 등
# 4) _P2 (맨 끝 append): transformers 4.57.6, accelerate 1.12.0, safetensors 0.8.0
#    -> _P2 안의 torch 2.15.0+cpu 가 .venv 의 torch+cu128 을 가리지 않도록 반드시 뒤에 둔다.
_P1 = E_ROOT + "/active_rule_induction/cache/deps"
_P2 = E_ROOT + "/cache/deps"


def _norm_p(p: str) -> str:
    return p.replace("\\", "/").rstrip("/")


def resolve_archive_path(path: str, must_exist: bool = True) -> str:
    """[R-1] 봉인 JSON 내 레거시 아카이브 접두어를 E_ARCHIVE_RO 로 치환·검증."""
    p = str(path).replace("\\", "/")
    for legacy in ("D" + ":/AI_Research_Restart_20261205", "d" + ":/AI_Research_Restart_20261205"):
        if p.startswith(legacy):
            p = E_ARCHIVE_RO + p[len(legacy) :]
            break
    if must_exist:
        assert os.path.exists(p), f"R-1 아카이브 경로 미존재: {p} (원본: {path})"
    return p


def configure_sys_path() -> None:
    """sys.path 우선순위를 안전하게 재정렬한다."""
    norm_code = _norm_p(CODE_DIR)
    norm_p1 = _norm_p(_P1)
    norm_p2 = _norm_p(_P2)
    norm_off = _norm_p(OFFICIAL_DATA_DIR)

    cleaned = []
    seen = set()
    for p in sys.path:
        np_p = _norm_p(p)
        if np_p in (norm_code, norm_p1, norm_p2, norm_off):
            continue
        if np_p not in seen:
            seen.add(np_p)
            cleaned.append(p)

    sys.path[:] = [CODE_DIR, _P1] + cleaned + [_P2, OFFICIAL_DATA_DIR]


configure_sys_path()


def verify_import_integrity() -> dict:
    """CPU 환경에서도 안전한 핵심 패키지 버전/경로 무결성 검증."""
    import torch
    assert "+cu" in torch.__version__, (
        f"CUDA PyTorch 가 아님: {torch.__version__} ({torch.__file__})"
    )
    import transformers
    import accelerate
    import safetensors
    import datasets
    import huggingface_hub
    import tokenizers

    return {
        "torch": torch.__version__,
        "torch_file": torch.__file__.replace("\\", "/"),
        "transformers": transformers.__version__,
        "transformers_file": transformers.__file__.replace("\\", "/"),
        "accelerate": accelerate.__version__,
        "safetensors": safetensors.__version__,
        "datasets": datasets.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "tokenizers": tokenizers.__version__,
        "hf_home": os.environ.get("HF_HOME", ""),
    }


def norm_text(s: str) -> str:
    """소문자, 영숫자 외 공백화, 공백 축약 (기존 S1~S3P4 동일 규약)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def para_hash(title: str, text: str) -> str:
    return hashlib.sha256(norm_text(title + "\n" + text).encode("utf-8")).hexdigest()[:24]


def text_hash(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()[:24]


def jload(path: str):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def jdump(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_jsonl(path: str):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def log(msg: str, name: str = "s4") -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(msg)
    print(line, flush=True)
    try:
        with open(LOG_DIR + "/" + name + ".log", "a", encoding="utf8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def gpu_memory_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def gpu_compute_procs():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
            text=True,
        )
        return [l for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return ["nvidia-smi 실패"]


# ------------------------------ G3 물리 박리 · G1 단회 개봉 금고 ------------------------------
@dataclasses.dataclass(frozen=True)
class InferenceInput:
    """G3 추론 입력 물리 박리 데이터클래스: 오라클 필드 차단, qid·question 만 허용."""
    qid: str
    question: str


def to_inference_input(row: dict) -> InferenceInput:
    """질문 행에서 qid·question 만 추출해 InferenceInput 으로 물리 절단한다."""
    qid = row.get("qid", row.get("id", ""))
    if not qid or "question" not in row:
        raise KeyError("InferenceInput 변환 실패: qid/id 또는 question 누락")
    return InferenceInput(qid=str(qid), question=str(row["question"]))


OPEN_COUNTER: dict[str, int] = {}


class BlindHoldoutVault:
    """G1 blind_holdout 단회 개봉 금고 (locked_cfg['go'] == True & OPEN_COUNTER <= 1)."""

    def __init__(self, max_opens: int = 1):
        self.max_opens = int(max_opens)
        self.counts: dict[str, int] = {}

    def open_holdout(self, split_path: str, locked_cfg_path: str, key: str = "default"):
        if not locked_cfg_path or not os.path.exists(locked_cfg_path):
            raise PermissionError(f"G1 금고 잠금: 잠금 설정 파일 없음 ({locked_cfg_path})")
        cfg = jload(locked_cfg_path)
        if cfg.get("go") is not True:
            raise PermissionError(f"G1 금고 잠금: locked_cfg['go'] != True ({cfg.get('go')!r})")
        nxt = int(self.counts.get(key, 0)) + 1
        if nxt > self.max_opens:
            raise PermissionError(
                f"G1 금고 단회 개봉 초과: key={key!r} count={nxt} > max_opens={self.max_opens}"
            )
        self.counts[key] = nxt
        OPEN_COUNTER[key] = int(OPEN_COUNTER.get(key, 0)) + 1
        return jload(split_path)


_DEFAULT_VAULT = BlindHoldoutVault(max_opens=1)


def open_blind_holdout(split_path: str, locked_cfg_path: str, key: str = "default"):
    """전역 단회 개봉 금고 진입점. OPEN_COUNTER[key] <= 1 및 locked_cfg['go'] == True 강제."""
    if int(OPEN_COUNTER.get(key, 0)) >= 1:
        raise PermissionError(f"G1 금고 단회 개봉 초과: OPEN_COUNTER[{key!r}]={OPEN_COUNTER[key]} >= 1")
    return _DEFAULT_VAULT.open_holdout(split_path, locked_cfg_path, key=key)

