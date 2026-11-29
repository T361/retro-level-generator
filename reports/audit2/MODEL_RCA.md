# Model root cause (H1, H3, H4, H6, H8), measured 2026-11-27 with the adherence planner OFF, frozen model step 18000, fast mode, seeds 1-20
Reproduce: `python scripts/audit2_model_rca.py` (raw numbers: `model_rca.json`); curves from `reports/dev_eval/C-*_p_dev_w5.json`.

**H1 scope mismatch: TRUE (main cause).** The caption describes ONE 16-column window and is repeated on every window. Mean objects for the caption "full floor. one pipe.":
width 16 (1 window) 1.35, width 48 (5 windows) 5.15, width 112 (13 windows) 12.0. "two enemies": 2.85 / 9.4 / 21.5. Counts scale with the number of windows.

**H3 the model cannot count exactly: PARTLY TRUE (loose, not blind).** Width 16, 20 seeds, got-count histograms:
"one pipe" 1:13, 2:7 (65% exact); "two pipes" 2:5, 3:11, 4:4 (25%); "one enemy" 0:8, 1:11, 3:1 (55%); "two enemies" 1:1, 2:7, 3:6, 4:6 (35%);
"a few enemies" (training meaning 3-4) 6:3, 7:8, 8:8, 9:1 (0% in range: the model over-draws). It knows "more or fewer" but not "exactly n".

**H6 CFG: FALSE as a lever.** P(exactly one pipe) at w = 1 / 3 / 5 / 7.5 / 10: 0.65 / 0.75 / 0.75 / 0.65 / 0.70, mean pipes 1.15-1.35. No scale fixes it (n=20 per cell, so differences are noise).

**H4 high bias or high variance: leaning HIGH VARIANCE, not high bias.** Dev, w=5, same prompts, by step (C-main): c_score 0.669 / 0.757 / 0.796 / 0.805 / 0.823 / 0.811 (6k..36k), exact match 0.009 -> 0.099 -> 0.081, copy rate 0.026 -> 0.052 -> 0.096 -> 0.157 -> 0.238 -> 0.267, median novelty 23 -> 12 -> 8 tiles. The C-x01 run keeps going: exact 0.142 and copy rate 0.351 at 40k. Quality gains flatten while copying the 31 training levels keeps growing, so more training buys memorisation, not counting; step 18000 was chosen before the copy rate climbed. Exact-count ability stays low at every step (bias-like), and caption buckets cannot express "exactly 3" at all (a few = 3-4), so a structured count conditioning (H5c) would be the principled model change.

**H5 four-way encoder comparison and any retraining: NOT RUN, deliberately.** The mission's own rule is "model work only if the constraint layer cannot reach the targets". It does (630/630 same seeds, 630/630 fresh seeds, 100/100 held-out prompts), a retrain needs a new FROZEN entry and a post-hoc test, and the dev set is 5 levels. Cost of the layer, measured: levels are sparser and CPU/cloud matching is weaker.

**H7 verification optimises the wrong thing: WAS TRUE, fixed in audit 1** (the loop now checks counts on the raw level; the route checker is still a heuristic, G-P5b fails).

**H8 post-processing changes what is shown: TRUE for 1 level in 15 (before audit2 fix).** "three pipes and 5 enemies" seed 4: raw 3 pipes, displayed 2. The display repair deleted a pipe cut in half by the end-of-level template (6 cells at the last content columns). Fixed: `adherence.evaluate_both` counts the raw AND the displayed content and the worse decides; test `test_counts_are_also_judged_on_what_the_player_sees`. After the fix the same seed shows 3 and raw == displayed on 15/15 levels.

## H5 four-way text-path comparison (trained 2026-11-27/28 on the RTX 3060 Ti, same seed/data/schedule as C-main, 24k steps, dev only)
Configs: `configs/ablations/text_{structured,minilm_tuned,both}.yaml` (code: `text/structured.py`, `text/minilm_tuned.py`, `build_conditioner`; tests `tests/test_text_variants.py`). Runs: `runs/C-struct`, `C-tuned`, `C-both`.
Reproduce: `python scripts/eval_dev.py runs/C-both/step_0024000.pt --w 5` and `python scripts/audit2_h5_counts.py runs/C-main/step_0024000.pt runs/C-struct/step_0024000.pt runs/C-tuned/step_0024000.pt runs/C-both/step_0024000.pt` (raw output `h5_counts.json`).

| variant | step | dev c_score | exact match | broken | novelty | copy rate | rare exact | single-window count exactness (5 captions x 40 seeds) |
|---|---|---|---|---|---|---|---|---|
| (a) frozen MiniLM + adapter (C-main) | 18k | 0.796 | 0.041 | 0.090 | 12 | 0.096 | 0.489 | 0.405 |
| (a) | 24k | 0.805 | 0.093 | 0.072 | 11 | 0.157 | 0.575 | 0.450 |
| (c) structured count-aware tokens | 18k | 0.788 | 0.081 | 0.058 | 12 | 0.090 | 0.516 | 0.430 |
| (c) | 24k | 0.801 | 0.064 | 0.029 | 11 | 0.165 | 0.559 | 0.535 |
| (b) top-2 MiniLM layers trained | 18k | 0.807 | 0.070 | 0.052 | 11 | 0.113 | 0.495 | 0.540 |
| (b) | 24k | 0.820 | 0.090 | 0.049 | 10 | 0.171 | 0.505 | 0.515 |
| (d) both (b)+(c) | 18k | 0.811 | 0.067 | 0.055 | 11 | 0.157 | 0.473 | 0.495 |
| (d) | 24k | 0.829 | 0.104 | 0.043 | 9 | 0.214 | 0.516 | 0.590 |

**Reading (honest):** every variant raises single-window count exactness by 6-14 points over the frozen text path (0.45 -> 0.52-0.59 at 24k) and the broken-structure rate falls, but exactness stays far below what a person means by "exactly two" (best 0.59; "a few enemies" 0.28-0.38), and the copy rate rises with the extra capacity (0.157 -> up to 0.214, novelty 11 -> 9), i.e. the variance side of H4 gets worse. Cells have 40 samples (about +-0.08), so the ranking among b/c/d is not resolved; only "all three beat frozen" is. The dev set is 5 levels. **Decision: keep the frozen step-18000 checkpoint.** The constraint layer already reaches 630/630 (fresh seeds, re-run after the last parser changes, see AUDIT2_REPORT), adopting a variant would need a new FROZEN entry, a new export, a post-hoc test-set run (the 6 test levels were used once) and a redeploy for a gain the layer makes invisible. Recommendation for future work: variant (d) with a copy-rate penalty; the finding that counting is mostly an interface problem (caption buckets and the per-window scope), not a text-encoder problem, stands.
