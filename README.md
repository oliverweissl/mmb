# MMBA: Multi-Modal Boundary Analyzer for vision-language models

MMBA finds the inputs at which a vision-language model changes its answer. One real-valued genotype edits the image (a smooth field on the VQGAN latent, weight `w_img`) and the question (a move of its SONAR sentence embedding, decoded back to a question, weight `w_txt`). Every input is scored by the teacher-forced log-likelihood of each candidate answer. MMBA searches for a crossing and shrinks it to an ON/OFF boundary pair.

## Install

Python 3.12 and a CUDA GPU for real models.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Data and models

Nothing is redistributed. Images go under `~/data`:
- ImageNet validation: `huggingface-cli download Tsomaros/Imagenet-1k_validation --repo-type dataset --local-dir ~/data/imagenet-val-hf`, then `export MMB_IMAGENET_DIR=~/data/imagenet-val-hf`.
- POPE / COCO: `huggingface-cli download lmms-lab/POPE --repo-type dataset --local-dir ~/data/pope`.
- Models: `Qwen/Qwen3.5-4B`, `OpenGVLab/InternVL3_5-4B-HF`, `mistralai/Ministral-3-3B-Instruct-2512`, the VQGAN f8-16384 codec; the SONAR text encoder/decoder ports `cointegrated/SONAR_200_text_encoder` and `raxtemur/SONAR_200_text_decoder` (CC-BY-NC 4.0) and OpenCLIP ViT-bigG/14 (RQ0 realism); they download on first use.

## Run

The experimental setup (configs, seed inputs, queue) is being rebuilt. One run: `python run.py <config.yaml> --device cuda`. Analysis: `python -m analysis.collect <runs_root> --out <csv>`, then `analysis.stats`, `analysis.plots`, `analysis.export`.

**RQ0 (operator calibration).** `./RQ0.sh` runs the binary search over `w_img` and `w_txt` (rule and parameters in `study/rq0/rq0.py`, inputs in `study/rq0/inputs.yaml`) into `runs/RQ0/`; it is resumable. `jupyter nbconvert --to notebook --execute --inplace RQ0.ipynb` reproduces the tables and the figure and writes `figures/rq0.pdf` and `generated/rq0.tex` into the paper (`MMB_PAPER`). Smoke test: `RQ0_SMOKE=1 RQ0_ROOT=runs/RQ0_SMOKE RQ0_MAX_STEPS=2 ./RQ0.sh`.

A run writes `runs/<exp>/<task>/<sut>/<arm>/s<seed>/<run>/`: `trace.parquet` (one row per model call), `stats.json`, `min_cross.*`, `first_cross.*` and `boundary_pair.json`.

## Layout

Replication package, not a library; run everything from the repository root.

- `run.py`: one test-input generation run from a YAML config.
- `mmb/`: the test-input generation pipeline only: `manipulators/` (latent image and latent text blocks), `sut/` (VLM scorers), `optimizers/` (MMBA and baselines), `objectives/`, `pipeline/` (config, seeds, tester loop, trace writer, resume), `core.py` (interfaces).
- `analysis/`: everything after generation: collection, statistics, figures, paper export, validity proxies.

## Licences

MIT, see LICENSE.
