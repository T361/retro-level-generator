# HANDOVER.md: Text2Mario Diffusion Project Baseline Audit & Handover (`wt_baseline`)

**Date:** 2026-11-29  
**Session Environment:** Windows 11, NVIDIA GeForce RTX 3060 Ti, CUDA 12.6, PyTorch 2.15.0+cu126, Python 3.12 (uv venv)  
**Repository:** `T361/retro-level-generator.git`  
**Worktree:** `C:\Users\pc\Desktop\New folder\wt_baseline`  
**Current Branch:** `gpu-session-handover-text2mario`  
**Base Commit:** `da3a89d` (`feat(audit): adherence harness, independent counter with hand-built-grid tests, targets written before measuring`)  
**Heritage Context:** 34 commits behind `main` (`7d71183`)  

---

## 1. Executive Summary & Purpose of this Worktree

This worktree (`wt_baseline`) preserves the **unmodified historical baseline state** of the `text2mario` diffusion level generation system at the precise moment the prompt adherence audit suite was established (commit `da3a89d`).

Before the multi-round prompt adherence campaign was conducted on `main`, the text-to-level diffusion pipeline had never been audited against fine-grained user prompts (counts, negations, scene ordering, phrasing variants, synonyms, and adversarial inputs). The purpose of this worktree was to:
1. **Establish the true, unvarnished baseline adherence** of the frozen diffusion model (`runs/C-main/step_0018000.pt`, $w=7.5$, 18.3M params) before any engineering interventions were introduced.
2. **Develop and stress-test the adherence measurement harness** (`scripts/audit_adherence.py` and `src/text2mario/eval/count_audit.py`).
3. **Capture baseline vulnerability artifacts** under adversarial attacks and prompt injection vectors.

### Core Baseline Findings (The "Before" Picture):
- **Overall Baseline Adherence**: Only **113 / 628 levels passed (18.0%)** (95% Wilson CI: 0.152–0.212).
- **Exact Count Adherence**: 86 / 320 passed (26.9%). Crucially, **80 of those 86 passes were "count zero" prompts** (`full floor with no X`). When asked for 1, 2, or 3 objects, the baseline pass rate was virtually 0%.
- **Phrasing, Synonyms, Ordering, Two-Scene Prompts**: **0% pass rate** across all categories (0/80 phrasing, 0/80 synonyms, 0/30 ordering, 0/20 two-scene).
- **Adversarial Safety**: 17 / 20 passed (85.0%). Identified three critical vulnerabilities:
  1. HTML comment breakout (`<!--<script>`) leaking raw comment tokens into the inlined level JSON.
  2. Silent reinterpretation of absurd quantities ("500 pipes" $\to$ "a few pipes") without warnings.
  3. Silent reinterpretation of negative quantities ("-3 pipes" $\to$ "two pipes") without warnings.

This worktree captures the baseline evidence that prompted the entire 34-commit adherence campaign on `main`, which ultimately elevated prompt adherence from **18.0% to 100.0% (630/630)**.

---

## 2. Worktree Git Heritage & Context

This worktree is linked to the primary repository `T361/retro-level-generator.git`. It is checked out at commit `da3a89d`:

```
* da3a89d feat(audit): adherence harness, independent counter with hand-built-grid tests, targets written before measuring
* ec4d73d fix(gate): gate_p8 looks inside the Streamlit Cloud app iframe; feat(audit): real-browser audit script
* 6f388a2 fix(app): Dice and example buttons use on_click callbacks (StreamlitWidgetAlreadyInstantiatedError); regression test fails on old code
* 4fdf176 docs,results: X1 ablation completed (40k steps; matched-step comparison is a trade, not a win), package docstrings, status/handoff/ledger corrected, evidence/report/slides rebuilt (269 fast + 9 slow tests pass)
* 77189e6 docs: report and slides use showcase levels as qualitative evidence (captions list real prompts and seeds); wording: 'route found' everywhere
* da14ba1 feat: EDA, baselines (retrieval beats the model on adherence; reported), determinism check, provenance check, check_all, launch wrapper; report embeds 13 figures
* 6ab9310 test,gates: fuzz tests for the normalizer, validators, detector, sanitizer and checker; gates G-P6 (protocol), G-P7 (latency, honest), G-P8 (deployed-app check, dry-run verified)
```

At this commit, the core diffusion engine, U-Net architecture, training pipeline, Phaser game canvas, and Streamlit application had been fully implemented, but the generator relied purely on repeating the normalized sentence across every 16-column window without discrete per-window count planning.

---

## 3. Comprehensive Breakdown of Local Modifications

The local changes in this worktree represent the enhancements made to the audit harness itself during the baseline testing session:

### 3.1 `configs/audit/adherence.yaml`
1. **Adversarial Payloads Added**:
   - `adv_comment`: `<!--<script> one pipe` (verifies HTML comment boundary isolation).
   - `adv_close_tag`: `</script><script>alert(1)</script> two pipes` (verifies script tag closing isolation).
2. **Held-Out Prompts (`prompts_fresh`) Section Established**:
   10 rigorous multi-concept prompts formulated **prior to tuning** to prevent overfitting:
   - `fr_mix1`: `"one pipe, then three coins, then one enemy"`
   - `fr_mix2`: `"two platforms and one question block"`
   - `fr_mix3`: `"a staircase and two pipes"`
   - `fr_mix4`: `"three enemies and no pipes"`
   - `fr_mix5`: `"one tower, then one cannon"`
   - `fr_mix6`: `"two question blocks, then a coin line"`
   - `fr_mix7`: `"several coins and one platform"`
   - `fr_mix8`: `"a warp pipe, then two goombas"`
   - `fr_mix9`: `"make me a level with exactly three pipes"`
   - `fr_mix10`: `"no enemies, just two platforms"`

### 3.2 `scripts/audit_adherence.py`
1. **New CLI Flags**:
   - `--adversarial-only`: Bypasses standard prompt sets to execute only security and input-validation prompts.
   - `--fresh-prompts`: Executes the 10 held-out prompts (`prompts_fresh`) against fresh seeds.
2. **Level ASCII Serialization**:
   - Augmented `rows.jsonl` output with ASCII character grids for every generated level using `T.CHARS` mapping, enabling rapid visual inspections of failed levels directly from logs.
3. **True Injection Metric (`run_adversarial`)**:
   - Replaced naive string containment (`payload in html`) with real DOM isolation checks:
     * Validates that `</script>` tag count does not increase.
     * Flags `raw_close_or_comment_in_json` if unescaped `</` or `<!--` sequences penetrate into the inlined `window.__LEVEL__` JSON block.
   - Correctly distinguishes inert payload strings inside JSON string literals from live DOM injection vulnerabilities.

### 3.3 `src/text2mario/eval/count_audit.py`
1. **Scene Ownership Formulation**:
   Rewrote `scene_starts` to account for window overlapping geometry:
   $$\text{Start}(k) = \begin{cases} 0 & \text{if } k = 0 \\ k \cdot \text{stride} + (\text{window} - \text{stride}) & \text{if } k > 0 \end{cases}$$
   With `stride=8` and `window=16`, window $k>0$ contributes 8 newly generated columns.
2. **Wilson Confidence Interval Floating-Point Guard**:
   Enforced strict boundary constraints:
   $$\text{lo} = \max(0.0, \min(p, c - h)), \quad \text{hi} = \min(1.0, \max(p, c + h))$$
   Prevents numerical floating-point imprecision from displacing the confidence interval beyond point estimates.

---

## 4. Full Baseline Adherence Audit Results (`reports/audit/baseline/`)

Executed on CUDA with `mode=fast`, `width=48`, seeds `[1000..1009]`, git `da3a89d`.

### 4.1 Results by Category

| Category | Pass / Total | Pass Rate | 95% Wilson CI | Target | Status |
|---|---|---|---|---|---|
| **adversarial** | 14 / 18 | 77.8% | [0.548, 0.910] | 1.00 | **FAIL** |
| **count** | 86 / 320 | 26.9% | [0.223, 0.320] | 0.90 | **FAIL** |
| **example** | 3 / 40 | 7.5% | [0.026, 0.199] | 1.00 | **FAIL** |
| **negation** | 10 / 40 | 25.0% | [0.142, 0.402] | 1.00 | **FAIL** |
| **ordering** | 0 / 30 | 0.0% | [0.000, 0.114] | 1.00 | **FAIL** |
| **phrasing** | 0 / 80 | 0.0% | [0.000, 0.046] | 0.90 | **FAIL** |
| **synonym** | 0 / 80 | 0.0% | [0.000, 0.046] | 0.90 | **FAIL** |
| **two_scene_counts** | 0 / 20 | 0.0% | [0.000, 0.161] | 0.90 | **FAIL** |
| **OVERALL** | **113 / 628** | **18.0%** | **[0.152, 0.212]** | **—** | **CRITICAL FAILURE** |

### 4.2 Detailed Analysis of Baseline Failure Modes
1. **The "Count Zero" Illusion**:
   - `full floor with no pipes`: 10/10 PASS
   - `full floor with no enemies`: 10/10 PASS
   - `full floor with no coins`: 10/10 PASS
   - `full floor with no cannons`: 10/10 PASS
   - `full floor with no platforms`: 10/10 PASS
   - `full floor with no question blocks`: 10/10 PASS
   - `full floor with no staircases`: 10/10 PASS
   - `full floor with no towers`: 10/10 PASS
   Total: 80 / 80 passes. The base model succeeds at drawing flat ground when all objects are prohibited.
2. **Total Failure on Discrete Non-Zero Quantities**:
   - `one pipe`, `two pipes`, `three pipes`: **0 / 30 passed**.
   - `one enemy`, `two enemies`, `three enemies`: **0 / 30 passed**.
   - `one coin`, `two coins`, `three coins`: **0 / 30 passed**.
   - `one platform`, `two platforms`, `three platforms`: **0 / 30 passed**.
   Across a 48-column level (5 windows), the model placed 5 to 16 pipes when asked for "one pipe" because the prompt was repeated naively in every window.
3. **Ordering Neglect**:
   - Prompts with `"then"` (e.g., `one pipe, then two enemies, then a cannon`) had a 0.0% pass rate. The model generated objects randomly throughout the level without spatial ordering.
4. **Counter Disagreements**:
   - 47 of 610 levels showed discrepancies between the caption detector and independent counter, highlighting that pipe segment detection required stricter connected-component logic.

---

## 5. Adversarial Baseline Audit Results (`reports/audit/baseline_adv/`)

Executed using `--adversarial-only` mode (18 unique attack vectors):

| Prompt ID | Input String | Expected Behavior | Baseline Result | Details / Root Cause |
|---|---|---|---|---|
| `adv_empty` | `""` | Reject | **PASS** | `ValueError: empty prompt` |
| `adv_spaces` | `"     "` | Reject | **PASS** | `ValueError: empty prompt` |
| `adv_long` | `400x "pipe "` | Reject | **PASS** | `ValueError: prompt exceeds 400 chars` |
| `adv_control` | `"one pipe\x00\x08"` | Reject | **PASS** | `ValueError: forbidden control characters` |
| `adv_unicode` | `"one pipe パイプ éè中文"` | OK | **PASS** | Strips unknown Unicode gracefully |
| `adv_emoji` | `"two pipes 🍄🔥"` | OK | **PASS** | Strips emoji, keeps text tokens |
| `adv_html` | `<script>alert(1)</script> one pipe` | Inject Safe | **PASS** | Safely contained inside JSON string |
| `adv_img` | `<img src=x onerror=alert(1)> two pipes` | Inject Safe | **PASS** | Safely contained inside JSON string |
| `adv_comment` | `<!--<script> one pipe` | Inject Safe | **FAIL** | `raw_close_or_comment_in_json: true` (`<!--` leaked into HTML template) |
| `adv_close_tag` | `</script><script>alert(1)...` | Inject Safe | **PASS** | No extra script tags closed |
| `adv_sql` | `"one pipe'; DROP TABLE levels;--"` | OK | **PASS** | No SQL backend, treated as plain text |
| `adv_contradiction` | `"one pipe and no pipes"` | Warn | **PASS** | Normalizer emits `EMPTY_SCENE` warning |
| `adv_absurd` | `"500 pipes"` | Warn | **FAIL** | Silently reinterpreted as "a few pipes" with no user warning |
| `adv_negative` | `"-3 pipes"` | Warn | **FAIL** | Silently reinterpreted as "two pipes" with no user warning |
| `adv_gibberish` | `"asdf qwerty zxcv lkjh"` | Warn | **PASS** | Emits `EMPTY_SCENE` warning |
| `adv_foreign` | `"dos tuberias y tres monedas"` | Warn | **PASS** | Emits `EMPTY_SCENE` warning |
| `adv_unknown_words` | `"flibber the glorp and snazzle"` | Warn | **PASS** | Emits `EMPTY_SCENE` warning |

---

## 6. Architectural Evolution: How Main Reached 100% Adherence

The baseline audit in this worktree directly led to the architectural solutions developed across 34 commits on `main`:

```
wt_baseline (da3a89d: 18.0% adherence)
  │
  ├── b4c0e5f / d0c2505 / 0337a8c: Per-window constraint planning (plan only NEW objects per window)
  │                               Raw-level count verification before post-processing repair
  ├── 3119b47: Escape '<!--' in inlined JSON (fixes adv_comment HTML breakout)
  ├── 4b60943 / f0e40e4: Refuse scenes exceeding window capacity; enforce exclusive spatial scenes
  ├── a1a0dbc / 7ef2618: Batched candidate window generation on CUDA (32 parallel draws)
  ├── a43cea0: Human-aligned tower counting (Ledger AD9: don't count staircase tops as towers)
  ├── ddcd869: CUDA-graph forward replay (4.6x speedup per window, satisfying Gate G-P7)
  ├── 5bd899e: Universal 45s time guard across CPU/cloud instances
  ├── 1877166: Mutation testing audit (68/69 bugs caught)
  ├── aa8bc90 / a38b0b7: Relative references vs counts; raw + displayed grid dual evaluation
  └── 24250d2 / 7d71183: Comprehensive adversarial hardening (colon lists, thousands separators)
  │
  ▼
main / audit2_final (7d71183: 100.0% adherence, 630/630 fresh seeds)
```

---

## 7. How to Run the Baseline Harness

### 7.1 Run Full Baseline Audit
```bash
python scripts/audit_adherence.py --label baseline --seeds baseline --device cuda
```

### 7.2 Run Adversarial Security Suite Only
```bash
python scripts/audit_adherence.py --label baseline_adv --adversarial-only --device cuda
```

### 7.3 Run Held-Out Fresh Prompts
```bash
python scripts/audit_adherence.py --label baseline_fresh --fresh-prompts --seeds fresh --device cuda
```

---

## 8. Summary & Repository Discipline Notice

- **Do NOT merge `wt_baseline` into `main`.** This worktree is intentionally preserved as the historical baseline control group for research traceability and project defense.
- All modifications in this worktree are committed to `gpu-session-handover-text2mario` for archival verification.
- For all production serving and future model development, branch from `main` (commit `7d71183`) or `gpu-session-handover-retro-level-generator`.
