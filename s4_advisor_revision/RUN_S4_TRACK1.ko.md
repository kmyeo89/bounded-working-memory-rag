# Sprint 4 Track 1 (`MuSiQue 1M` 7종 기준선) 본 실행 기록 (`RUN_S4_TRACK1.ko.md`)

- **실행 일시**: 2026-12-14 17:21:07 ~ 2026-12-14 22:52:50 (+09:00)
- **작업 디렉터리**: `./s4_advisor_revision`
- **Python 실행 파일**: `python`
- **환경 변수**: `PYTORCH_CUDA_ALLOC_CONF` 미설정 확인
- **GPU**: `NVIDIA GeForce RTX 5090` (32,607 MiB)

---

## 1. 단계별 실행 결과

| 단계 | 명령 | 시작 시각 (+09:00) | 종료 시각 (+09:00) | 소요 시간 (초) | 종료 코드 | 로그 |
| --- | --- | --- | --- | ---: | ---: | --- |
| `tune` v2 | `s4_run_track1.py --stage tune --resume` | 2026-12-14 17:21:07 | 2026-12-14 17:27:26 | 378.77 | 0 | `work/logs/track1_tune_v2.log` (`go=True`, 7/7 통과) |
| `final` (`n=600`) | `s4_run_track1.py --stage final --resume` | 2026-12-14 17:28:16 | 2026-12-14 22:21:55 | 17,618.19 | 0 | `work/logs/track1_final.log` |
| `latency` (`N_30, bs=1`) | `s4_run_track1.py --stage latency --resume` | 2026-12-14 22:22:07 | 2026-12-14 22:52:50 | 1,843.28 | 0 | `work/logs/track1_latency.log` |

---

## 2. 주요 지표 요약 (`holdout_eval n=600` & `N_30 bs=1`)

| 알고리즘 | EM (%) | F1 (%) | NM F1 (%) | AWM-Comp (%) | Avg Rds | N_30 Lat mean/p95 (s) | P4 vs Algo (pp, 95% CI, Holm p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `recomp_extractive_2k` | 33.50 | 39.44 | 36.11 | 42.50 | 1.00 | 3.59 / 4.22 | `+14.67` `[+9.54, +19.80]`, `p=2.9e-6` |
| `crag_selective_2k` | 30.17 | 35.52 | 31.32 | 17.33 | 1.38 | 5.78 / 7.11 | `+18.59` `[+12.68, +24.50]`, `p=4.3e-7` |
| `flare_direct_2k` | 41.17 | 47.62 | 44.43 | 51.67 | 2.32 | 8.13 / 14.91 | `+6.48` `[+0.53, +12.44]`, `p=0.0334` |
| `iter_retgen_2k` | 35.00 | 42.24 | 38.81 | 53.17 | 4.00 | 14.97 / 17.53 | `+11.87` `[+6.47, +17.27]`, `p=0.00026` |
| `iter_retgen_native` | 43.00 | 50.00 | 46.13 | 70.17 | 4.00 | 15.03 / 18.71 | `+4.10` `[+1.31, +6.90]`, `p=0.0193` |
| `ircot_2k` | 40.33 | 46.69 | 42.46 | 47.17 | 2.23 | 6.66 / 10.60 | `+7.42` `[+2.17, +12.67]`, `p=0.0194` |
| `ircot_native` | 40.33 | 47.00 | 42.93 | 54.00 | 2.15 | 6.98 / 11.39 | `+7.11` `[+1.87, +12.35]`, `p=0.0194` |

---

## 3. 주요 산출물 크기 및 SHA-256 봉인

기준 경로: `${SLPM_WORK_ROOT:-./work}/`

| 상대 경로 | 크기 (bytes) | SHA-256 |
| --- | ---: | --- |
| `tune/locked_track1_cfg.json` | 2,257 | `935DA81720D292D441767BEEC3517344AF7E8CAFF37FE9EFA4BB1B9E32CE85FF` |
| `final/s4_track1_summary.json` | 104,276 | `5FA5A8E50160405FB4A26FD913227D1034C1F6E3A2980D042D06EB7A71207432` |
| `final/s4_track1_latency_n30.json` | 6,615 | `892D946669B0FBDABE862DC6A3A2539146F4F3A8859A3AD348B3FCAEAC2A7446` |

---

## 4. 종료 후 자원 정리 상태 확인

- **`nvidia-smi --query-gpu=name,memory.used,memory.total`**: `NVIDIA GeForce RTX 5090, 0 MiB, 32607 MiB`
- **`nvidia-smi --query-compute-apps`**: 없음 (`0`개)
- **`Get-Process python`**: 없음 (`0`개)
