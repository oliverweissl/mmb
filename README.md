# MMBA: Multi-Modal Boundary Analyzer for vision-language models

MMBA tests a vision-language model (VLM) by searching for the inputs at which it changes its answer, and then isolates which modality the failure depends on. One real-valued genotype edits the image (a field on the VQGAN latent, snapped to live codewords, weight `w_img`) and the question (a move of its SONAR sentence embedding decoded back to a question, plus three orthographic operators, weight `w_txt`). Every input is scored by the teacher-forced log-likelihood of each candidate answer.
- Stage 1 searches for a failing input and bisects the common scale to a boundary pair: one failing and one passing input.
- Stage 2 applies the image part and the question part of the failing input alone. It classifies the failure as image-driven, text-driven, redundant or joint, and bisects each responsible part to a minimal witness.

## Set up and run with a coding agent

You can hand the set-up and the experiments to a coding agent (Claude Code, Codex, Cursor, Aider or similar) that can run shell commands in a clone of this repository. Paste a prompt like this, adapted to your goal:

```text
You are working in a clone of the MMBA repository (README.md describes it). Set it up and run experiments for me.

1. Read README.md first, then the headers of RQ0.sh, RQ1.sh and the script you are about to run;
   each script documents its options and outputs in its first lines.
2. Set up: create the Python 3.12 venv and install requirements.txt (CUDA wheels as in "Install").
   Check that a CUDA GPU is visible (python -c "import torch; print(torch.cuda.is_available())").
   Download the data listed under "Data and models" if it is missing; ask me before large downloads
   or before anything that needs a login or a licence acceptance (gated Hugging Face models).
3. Verify with the smoke tests before any full run: RQ1_SMOKE=1 ./RQ1.sh, then
   RQ0_SMOKE=1 RQ0_ROOT=runs/RQ0_SMOKE RQ0_MAX_STEPS=2 ./RQ0.sh. Report what they wrote under runs/.
4. Then run what I ask for: <e.g. the full RQ1 study / one model and task / a new model / a new seed set>.
   Use the drivers and scripts listed under "Run" and "Reproducing the paper"; do not write your own
   variants of existing steps.
5. Report the numbers the scripts print, with the command that produced them. Do not round or
   re-derive results by hand.

Rules:
- Run everything from the repository root with PYTHONPATH=.
- One GPU job at a time, one model x task per process; long runs are resumable, so after a crash
  rerun the same command instead of starting over or deleting outputs.
- Never edit code while a run is in progress, and never change scoring settings to make runs faster
  (batched scoring changes the scores; see "Notes for agents" below).
- Keep the seeds, budget and weights identical across models and tasks; if something must be
  shrunk, shrink it for every model and task.
- Ask before deleting anything under runs/.
```

### Notes for agents

- **Canonical scoring.** Every input is scored on its own (`sut.batched_scoring: false`, `image.decode_batch_size: 1`, `text.batch_size: 1`). Batching changes the bf16 scores and makes failures irreproducible; the tester logs a `NON-CANONICAL SEARCH SCORING` warning when a config deviates.
- **Ministral-3's chat template writes the current date** into its system prompt, so its scores change from day to day. Re-scoring scripts use the date of the original run; keep that behaviour in any new script that re-scores stored inputs.
- **GPU vs CPU.** `run.py`, the drivers and the scripts marked GPU in the table below load the models. Everything in `analysis/` runs on the CPU from the stored runs and the CSVs in `runs/<exp>/analysis/`.
- **New model or task.** Add a scorer in `mmb/sut/` only if the model needs a non-default chat template, then generate configs with `study/rq1/rq1.py configs` and run a smoke test first. Seeds must be answered correctly by every model under test (`study/seeds/eligibility.py`).
- **Recalibrate** `w_img`/`w_txt` with `./RQ0.sh` when you change a manipulator or the set of models; the weights in `runs/RQ1/configs` were calibrated for the three models of the paper.

## Install

Python 3.12 and one CUDA GPU for the model runs; every analysis script runs on the CPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Data and models

Nothing is redistributed.
- **ImageNet validation**: `huggingface-cli download Tsomaros/Imagenet-1k_validation --repo-type dataset --local-dir ~/.cache/imagenet`. The configs read it from `cache_dirs: [~/.cache/imagenet]`.
- **POPE / COCO**: `huggingface-cli download lmms-lab/POPE --repo-type dataset --local-dir ~/data/pope`.
- **Systems under test**: `Qwen/Qwen3.5-4B`, `OpenGVLab/InternVL3_5-4B-HF`, `mistralai/Ministral-3-3B-Instruct-2512`.
- **Manipulators**: the VQGAN f8-16384 codec, and the SONAR text encoder/decoder ports `cointegrated/SONAR_200_text_encoder` and `raxtemur/SONAR_200_text_decoder` (CC-BY-NC 4.0).
- **Analysis models**:
  - OpenCLIP ViT-bigG/14 (RQ0 realism);
  - the validity oracles of `analysis/oracles.py`: a ConvNeXt-Base ImageNet classifier, the OWLv2 open-vocabulary detector and a DeBERTa-v3 NLI cross-encoder;
  - the `gpt2-large` tokenizer, a word-frequency proxy for the spelling corrector in `study/remedy/remedy.py`.
  
  All models download from the Hugging Face hub on first use.
- **System packages and network**:
  - the spelling corrector needs the word list `/usr/share/dict/american-english` (Debian/Ubuntu package `wamerican`);
  - the chat-template audit (`study/template_audit/audit.py`) fetches template files from the Hugging Face hub (anonymous access, no weights).

## Run

Everything runs from the repository root with `PYTHONPATH=.`. One run: `python run.py <config.yaml> --device cuda`. A run writes `runs/<exp>/runs/<task>/<sut>/<run>/`:
- `trace.parquet` and `convergence.parquet`: the search log;
- `canonical_trace.parquet`: every input scored alone;
- `stats.json`;
- `first_cross.*`: the first failing input of the search;
- `stage1_boundary_pair.json` and `stage1_on.png` / `stage1_off.png`: the boundary pair;
- `stage2_isolation.json` and `stage2_*.png`: the part-alone inputs and minimal witnesses;
- `anchor_recon.png`: the codec reconstruction of the seed.

The drivers are resumable: rerun them after a crash.
- **RQ0 (calibration)**: `./RQ0.sh` bisects `w_img` and `w_txt` (rule and parameters in `study/rq0/rq0.py`, inputs in `study/rq0/inputs.yaml`). The paper's image-only and text-only calibrations are the roots `runs/RQ0_CELLSNAP` and `runs/RQ0_ORTHO`; the options for each are documented in the header of `RQ0.sh`.
- **RQ1-RQ3 (MMBA)**: `./RQ1.sh` writes the configs (`study/rq1/rq1.py configs`, seed inputs `study/seeds/inputs.csv`), runs stage 1 and stage 2 for 3 models x 2 tasks x 192 seeds into `runs/RQ1/`, and summarises them.
- **Random-search baseline**: `python study/rq1/random_configs.py` copies `runs/RQ1/configs` to `runs/RQ1_RANDOM/configs` with `optimizer.algorithm: random`. Then run `python run.py <cfg> --resume` for each config, as in `RQ1.sh`.
- **Smoke tests**: `RQ1_SMOKE=1 ./RQ1.sh`; `RQ0_SMOKE=1 RQ0_ROOT=runs/RQ0_SMOKE RQ0_MAX_STEPS=2 ./RQ0.sh`.

## Reproducing the paper

The scripts marked GPU re-score stored inputs on the models. Every other step runs on the CPU from the per-run files or from the CSVs in `runs/RQ1/analysis/`.

| Paper artefact | Produced by |
|---|---|
| RQ0 calibration, Fig. RQ0 | `./RQ0.sh` (`study/rq0/rq0.py`) -> `analysis/rq0.py` |
| Seed inputs (192 per task) | `study/seeds/eligibility.py` (GPU) -> `study/seeds/inputs.csv` |
| RQ1/RQ2 runs (stage 1 + 2) | `./RQ1.sh` (`study/rq1/rq1.py`, `run.py`) |
| Table RQ1 (failure rate, classes, closeness to the seed, cost) | `analysis/rq1.py` -> `analysis/paper_tables.py` |
| Wilson intervals, chi-squared tests of the class shares | `analysis/ci.py` |
| Random-search baseline, McNemar test | `study/rq1/random_configs.py`, `run.py` -> `analysis/baseline.py` |
| Fig. parts alone, witness pairs, gallery; edit types, key words | `analysis/rq2.py` |
| Fig. decision space | `analysis/decision_space.py` |
| Transfer (Fig.), co-failing seeds, test prioritisation (APFD) | `study/transfer/transfer.py` (GPU) -> `analysis/transfer.py`, `analysis/prioritisation.py` |
| Grey-image answers (language prior) | `analysis/prior.py` |
| Sensitivity of the classes to the weights | `study/sensitivity/sensitivity.py` (GPU) -> `analysis/sensitivity.py` |
| Validity oracles | `analysis/oracles.py` |
| Stability controls and remedies | `study/remedy/remedy.py` (GPU; `--summary`) |
| Actionable failures, Fig. triage | `analysis/actionable.py` -> `analysis/paper_tables.py` |
| Failures past the boundary (g <= -1) | `study/deep/deep.py` (GPU; `--summary`) |
| Scored vs generated answers | `study/generation/generation.py` (GPU; `--summary`) |
| Chat-template audit | `study/template_audit/audit.py` |
| Interaction of the image and question parts | `analysis/interaction.py` |
| Validity of deep failures, extra question controls (five controls) | `study/triage_more/triage_more.py` (GPU; `--oracles`, `--summary`) |
| Review checks: generated answers, label length, stability rate, operators, counts | `analysis/review3.py` |

## Layout

Replication package, not a library.

- `run.py`: one test run from a YAML config.
- `RQ0.sh`, `RQ1.sh`: the study drivers.
- `mmb/`: the pipeline:
  - `manipulators/`: the image and text blocks;
  - `sut/`: the VLM scorers;
  - `optimizers/`: MMBA and random search;
  - `objectives/`;
  - `pipeline/`: config, seeds, tester loop with stage 1 and 2, trace writer, resume;
  - `core.py`: the interfaces.
- `study/`: experiment set-up and GPU re-scoring scripts, one directory per study.
- `analysis/`: CPU analysis, paper tables and figures.

## Licences

MIT, see LICENSE.
