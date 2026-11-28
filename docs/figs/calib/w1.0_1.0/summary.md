# Calibration round w1.0_1.0: quick summary

Crossing = a crossing within the budget (canonical scoring). Cells: held-out calibration cells.

margin closed = 1 - min(sign(g0) g) / |g0| over the run (>= 100 % = crossed); median over cells.

| SUT | task | arm | crossed / n | share | median margin closed | median min magnitude |
|---|---|---|---|---|---|---|
| internvl | imagenet | MMBA (a0) | 2 / 8 | 25% | 75% | 0.577 |
| internvl | imagenet | text-only (a6) | 2 / 8 | 25% | 57% | 0.550 |
| internvl | imagenet | image-only (a7) | 0 / 8 | 0% | 22% | nan |
| internvl | pope | MMBA (a0) | 4 / 8 | 50% | 87% | 0.313 |
| internvl | pope | text-only (a6) | 1 / 8 | 12% | 24% | 0.550 |
| internvl | pope | image-only (a7) | 4 / 8 | 50% | 57% | 0.331 |
| ministral | imagenet | MMBA (a0) | 1 / 8 | 12% | 58% | 0.590 |
| ministral | imagenet | text-only (a6) | 1 / 8 | 12% | 40% | 0.800 |
| ministral | imagenet | image-only (a7) | 0 / 8 | 0% | 10% | nan |
| ministral | pope | MMBA (a0) | 4 / 8 | 50% | 96% | 0.400 |
| ministral | pope | text-only (a6) | 3 / 8 | 38% | 52% | 0.450 |
| ministral | pope | image-only (a7) | 1 / 8 | 12% | 21% | 0.429 |
| qwen | imagenet | MMBA (a0) | 1 / 8 | 12% | 63% | 0.479 |
| qwen | imagenet | text-only (a6) | 0 / 8 | 0% | 55% | nan |
| qwen | imagenet | image-only (a7) | 0 / 8 | 0% | 37% | nan |
| qwen | pope | MMBA (a0) | 1 / 8 | 12% | 56% | 0.113 |
| qwen | pope | text-only (a6) | 0 / 8 | 0% | 40% | nan |
| qwen | pope | image-only (a7) | 2 / 8 | 25% | 20% | 0.298 |

## Text-only vs image-only (exact McNemar on matched cells)

| SUT | n matched | both | text only | image only | neither | p |
|---|---|---|---|---|---|---|
| internvl | 16 | 1 | 2 | 3 | 10 | 1 |
| ministral | 16 | 0 | 4 | 1 | 11 | 0.375 |
| qwen | 16 | 0 | 0 | 2 | 14 | 0.5 |
| all | 48 | 1 | 6 | 6 | 35 | 1 |

Canonical consistency: 0 run(s) with canonical_consistent = false.
Pairs: {'own_phase2': 27}; kinds: {'text_step': 14, 'continuous': 13}.
