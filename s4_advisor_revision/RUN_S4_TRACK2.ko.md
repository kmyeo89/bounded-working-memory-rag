# Sprint 4 Track 2 (`Track 2A 타 백본·규모` + `Track 2B Phi-4 L21 1,500-step LoRA-RbS`) 본 실행 기록 (`RUN_S4_TRACK2.ko.md`)

- **실행 일시**: 2026-12-15 06:30:34 ~ 2026-12-15 16:41:00 (+09:00)
- **작업 디렉터리**: `./s4_advisor_revision`
- **Python 실행 파일**: `python`
- **환경 변수**: `PYTORCH_CUDA_ALLOC_CONF` 미설정 확인
- **GPU**: `NVIDIA GeForce RTX 5090` (32,607 MiB)

---

## 1. 실행 이력

| 회차 | 명령 | 시작 시각 (+09:00) | 종료 시각 (+09:00) | 소요 시간 (초) | 종료 코드 | 비고 |
| --- | --- | --- | --- | ---: | ---: | --- |
| 1차 (오류 중단) | `s4_run_track2.py --track all --stage all --resume` | 2026-12-15 06:30:34 | 2026-12-15 07:41:17 | 4,243.28 | 1 | `gate` 3종, `phi4_mini cb/2k/32k/p3gen/p4gen` 완료 후 `ircot_native`에서 SDPA non-contiguous `attn_mask` 오류로 중단(`#346`) |
| 2차 (서버 재시작 중단) | `s4_run_track2.py --track all --stage all --resume` | 2026-12-15 07:44:08 | 2026-12-15 12:01:17 (재시작) | — | 중단 | `#348` SDPA 패치 후 재개. `Track 2A` 15개 본평가 파일 100% 완주 + `Track 2B` `step 300/1500` 체크포인트 보존 |
| 3차 (최종 완료) | `s4_run_track2.py --track all --stage all --resume` | 2026-12-15 12:01:29 | 2026-12-15 16:41:00 | 16,770.19 | 0 | `Track 2A` 자동 스킵, `Track 2B` `step 300` 복원 → `600 (0.0806)` → `900 (0.0308)` → `1200 (0.0116)` → `1500 (0.0110)` 완료 → `cap8 n=274` 평가 및 `s4_track2_summary.json` 생성 |

---

## 2. 주요 지표 요약 (`s4_track2_summary.json`)

### 2.1 `Track 2A` (`cap8 n=274`, `1pass_32k` `cap3 n=132`)
| 백본 | 조건 | F1 (%) | EM (%) | Avg Rds |
| --- | --- | ---: | ---: | ---: |
| `phi4_mini` | `closed_book` | 10.41 | 9.85 | 1.00 |
| `phi4_mini` | `1pass_2k` | 45.40 | 33.58 | 1.00 |
| `phi4_mini` | `1pass_32k_n132` | 50.47 | 37.88 | 1.00 |
| `phi4_mini` | `ircot_native` | 50.72 | 37.59 | 1.62 |
| `phi4_mini` | `iter_retgen_2k` | 44.46 | 32.85 | 2.96 |
| `phi4_mini` | `p3_gen` | 42.94 | 32.12 | 1.64 |
| `phi4_mini` | `p4_gen` | 44.22 | 33.21 | 2.31 |
| `ministral_8b` | `closed_book` | 22.66 | 18.61 | 1.00 |
| `ministral_8b` | `1pass_2k` | 44.50 | 35.04 | 1.00 |
| `ministral_8b` | `1pass_32k_n132` | 41.36 | 31.06 | 1.00 |
| `ministral_8b` | `ircot_native` | 57.75 | 46.72 | 3.30 |
| `ministral_8b` | `iter_retgen_2k` | 48.72 | 38.69 | 2.68 |
| `ministral_8b` | `p3_gen` | 44.27 | 34.31 | 1.61 |
| `ministral_8b` | `p4_gen` | 47.87 | 38.32 | 2.01 |
| `qwen3_4b` | `p4_gen` (브리지) | 55.12 | 46.35 | 2.65 |

### 2.2 `Track 2B` (`Phi-4-mini L21 1,500-step LoRA-RbS`, `cap8 n=274`)
| 조건 | F1 (%) | EM (%) | Avg Rds |
| --- | ---: | ---: | ---: |
| `C0_PHI4_HYB` | 43.03 | 32.85 | 1.00 |
| `P3_SINGLE_PHI4` | 45.61 | 35.77 | 1.65 |
| `P4_SINGLE_PHI4` | 47.07 | 37.59 | 2.14 |

---

## 3. 주요 산출물 크기 및 SHA-256 봉인

기준 경로: `${SLPM_WORK_ROOT:-./work}/`

| 상대 경로 | 크기 (bytes) | SHA-256 |
| --- | ---: | --- |
| `final/s4_track2_summary.json` | 162,711 | `30FEA35487C526807B88DB59A8F0ED6BE38C4E5C2ECEDB885A738D5DB9060AAA` |
| `tune/locked_track2b_cfg.json` | 2,112 | `4E5AAF47C80DAB47E0A1E1AAF71B4E1AF547673EAC20B8D2CD8CB91688C4F646` |

---

## 4. 종료 후 자원 정리 상태 확인

- **`nvidia-smi --query-gpu=name,memory.used,memory.total`**: `NVIDIA GeForce RTX 5090, 0 MiB, 32607 MiB`
- **`nvidia-smi --query-compute-apps`**: 없음 (`0`개)
- **`Get-Process python`**: 없음 (`0`개)
