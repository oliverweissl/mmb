# RQ0 calibration: handover (2026-11-29)

The previous implementation was removed. This note describes what the calibration should be, so it can be rewritten.

## Goal
Find the block weights w_img and w_txt, on a **continuous scale**, by **binary search**.
- w_img scales the image edit. w_txt scales the text edit.
- One search per weight. The text-only arm (a6) depends only on w_txt and the image-only arm (a7) only on w_img, so one step advances both searches.
- Target: the smallest weight at which that channel alone finds a flipping pair in >= 50 % of runs.
- Interval [1, 2]. The first search step tests 2; then the midpoint each step, keeping the half that contains the target; stop when the interval is 0.25 wide.
- The paper text (04_study, "Operator calibration") already describes this.

## Requirements that were violated
1. **Same n for every model at every weight.**
   - A step counts only when all (task x SUT x cell) runs are finished: 2 tasks x 3 SUTs (Qwen, InternVL, Ministral) x 8 held-out cells = 48 runs per arm.
   - Never plot or decide on a partial step.
   - Never pool different model sets across weights. The old figure compared w=1 (3 models) with w=2 (Qwen only) and showed a fake drop.
2. **The figure**:
   - x-axis: every weight tested by the search (multiple points, non-integer as the search proceeds).
   - y-axis: effectiveness, i.e. the share of runs that found a flipping pair (crossing), with 95 % CIs.
   - One line for text only (vs w_txt) and one for image only (vs w_img). Full MMBA only as the final check.
   - Panels: both tasks, ImageNet, POPE.
3. **Do only the requested work.** No extra validity sweeps or unrequested model runs. Run models on the GPU, sized to fit next to the run queue.
4. **Always push paper changes after committing.**

## Data that exists
- `runs/CALIB/w1.0_1.0`: complete. 48 runs each for a6, a7 and a0 (a0 = full MMBA). Configs are in configs/generated/CALIB/w1.0_1.0.
- `runs/CALIB/w2.0_2.0`: running in C2's queue (started about 11:20). As of 14:30 only the Qwen runs had finished, and the queue was still on Qwen.
- On matched Qwen cells, w=1 and w=2 gave the same crossings (text 0/16, image 1/12, MMBA 1/8). For the image arm, the median share of the anchor margin it closes is higher at w=2 (ImageNet 0.37 -> 0.59).

## Check before the rewrite: does w_txt do anything?
At w_txt=2, Qwen text-only runs on 8 of 16 cells closed exactly the same share of the anchor margin as at w_txt=1 (for example 0.758 = 0.758; listed per cell in the session table), and every cell crossed equally. That suggests the text weight is capped by the question pool: pool distances only go up to d_max 0.25, so a larger w_txt may reach no new questions. Verify how question_pool applies w_txt (C1's operator) before spending more compute on text steps.

## Removed
- mmb: scripts/make_calib_round.py, scripts/analysis/calib_round_quick.py, calib_wimg_check.py, calib_wimg_bisect.py, calib_strength_curve.py, scripts/calib_bisect.py.
- mmb: docs/figs/calib/{w1.0_1.0, wimg_check, wimg_bisect, strength}.
- Paper: commit dfdf489 reverted (d86eacb, pushed). The paper is back to its earlier step-1 trajectory figure from C1/C2's export.
- Kept: runs and configs under runs/CALIB and configs/generated/CALIB (data, plus C2's running queue), and the unrelated content-block prototype.
