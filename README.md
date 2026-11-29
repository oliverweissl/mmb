# MMBA: Multi-Modal Boundary Analyzer for vision-language models

MMBA (package `mmb`) finds the inputs at which a vision-language model changes its answer. One real-valued genotype edits the image (a smooth field on the VQGAN latent, weight `w_img`) and the question (a choice from a validated pool of rephrased questions, `configs/text/question_pool.json`, weight `w_txt`). Every input is scored by the teacher-forced log-likelihood of each candidate answer. MMBA searches for a crossing and shrinks it to an ON/OFF boundary pair.

## Install

Python 3.12 and a CUDA GPU for real models.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e . --no-deps
python -m spacy download en_core_web_sm
```

## Data and models

Nothing is redistributed (see THIRD-PARTY-NOTICES.md). Images go under `~/data`:
- ImageNet validation: `huggingface-cli download Tsomaros/Imagenet-1k_validation --repo-type dataset --local-dir ~/data/imagenet-val-hf`, then `export MMB_IMAGENET_DIR=~/data/imagenet-val-hf`.
- POPE / COCO: `huggingface-cli download lmms-lab/POPE --repo-type dataset --local-dir ~/data/pope`.
- Seed inputs: `cells/<task>_cells.yaml` (study) and `cells/<task>_calib*.yaml` (held-out calibration).
- Models: `Qwen/Qwen3.5-4B`, `OpenGVLab/InternVL3_5-4B-HF`, `mistralai/Ministral-3-3B-Instruct-2512`, the VQGAN f8-16384 codec; they download on first use.

## Run

```bash
python scripts/make_calib_round.py --w-img 1 --w-txt 1        # calibration configs -> configs/generated/CALIB/
python scripts/make_main_queue.py                             # study configs -> configs/generated/MAIN/
scripts/run_queue.sh configs/generated/<EXP> [logdir]         # serial, resumable
python -m mmb.analysis.calibration analyze runs/CALIB/<step> ... --out results/calib
scripts/analysis/export_to_paper.sh <paper_repo>              # tables, figures, numbers of the paper
```

A run writes `runs/<exp>/<task>/<sut>/<arm>/s<seed>/<run>/`: `trace.parquet` (one row per model call), `stats.json`, `min_cross.*`, `first_cross.*` and `boundary_pair.json`.

## Layout

`mmb/evolutionary` tester; `mmb/optimizer` MMBA and baselines; `mmb/manipulator` image and text blocks; `mmb/sut` VLM scorers; `mmb/analysis`, `mmb/validity`; `configs/`; `cells/`; `scripts/`.

## Licences

Code: LICENSE (PolyForm Noncommercial 1.0.0). Data and figures: LICENSE-DATA (CC BY-NC 4.0). Third-party terms: THIRD-PARTY-NOTICES.md.
