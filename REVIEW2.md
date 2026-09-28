# Re-audit: changes since REVIEW.md

Same repo at `/Users/hiro/Projects/active/turn-taking`, updated manuscript `turn_taking_elife.docx`. Items reference numbers in REVIEW.md.

## Resolved

| Ref  | What was fixed | Where |
| ---- | -------------- | ----- |
| §1.1 partial | `abs_diff` and the per-ROI `baseline_mean_*` covariate were removed from the base/full LMM formulas. | `workflow/scripts/fit_lmm.R:230-240` (no `abs_diff`, no `include_neural_baseline` branch) |
| §1.4 | Page 24 of the manuscript now says "computing **square of the magnitude** of the analytic signal," matching the squared envelope in code. | manuscript page 24; `analysis/datasets/evoked_dataset.py:105`, `analysis/mixed_effect/eeg_features.py:137` |
| §1.5 | Adjacency described as "10-20 compatible biosemi64 montage." | manuscript page 22 |
| §1.6 / §2.6 | Decoding cluster test now crops to `[cluster_tmin_s, cluster_tmax_s] = [-2.0, 0.0]` before the permutation test; new helper `crop_square_scores_to_time_window` and stored crop attrs in HDF5. Manuscript Fig 7 caption now reports "between −2000 and −1500 ms" instead of "−2200 and −1500 ms," consistent with the crop. | `cli/commands/decoding_cluster.py:99-104, 132-137`; `stats/cropping.py:59-107`; `configs/decoding.yaml:15-16`; manuscript p.12 |
| §1.2 (internal arithmetic) | Manuscript now says "Thirty four healthy adults (**seventeen** dyads)," so 34 = 17 × 2 is internally consistent. | manuscript page 21 |
| §2.1 | Duplicate `equalize_epoch_counts` call removed from `evoked_dataset.py`; only the call inside `split_epochs_median` remains. | `analysis/datasets/evoked_dataset.py:307-312` (no extra equalize); `analysis/selection.py:73` (the surviving one) |
| §2.5 | FDR (Benjamini–Hochberg) is now computed in R and persisted: `add_fdr_columns()` writes `lrt_comparisons_fdr.csv`. The Snakefile makes that file the input to `final_table1_lmm_results`. The viz script only re-derives FDR if the column is missing, so the table picks up the persisted values. | `workflow/scripts/fit_lmm.R:54-75, 356-361`; `workflow/rules/stats.smk:21, 313, 333`; `workflow/rules/viz.smk:282-298`; `cli/commands/viz/lmm_table.py:164-178` |
| §3.1 | `old_stuff/` removed. | filesystem |
| §3.2 | Top-level `figures/` removed (the canonical figure code is `src/turntaking/viz/figures/`). | filesystem |
| §3.3 | `Library/Caches/` cleaned out (the directory is now empty — see "Minor leftover" below). | filesystem |
| §3.4 | `bootstrap.smk` (and its dead `analyze_erp` rule) removed; `Snakefile` no longer includes it. | `workflow/rules/`, `workflow/Snakefile:55-60` |
| §3.5 | `src/turntaking/analysis/datasets/decoding_dataset.py` and the dependent test were removed; only the production module `analysis/decoding/dataset.py` remains. | `src/turntaking/analysis/datasets/` |
| §3.8 | `print(CONFIG_FILE)` debug line gone from `Snakefile`; `_dataset_subject_subset_key()` now returns plain `"include"` instead of the `"inc" "lude"` linter dodge. | `workflow/Snakefile`; `workflow/rules/preprocessing.smk:127-128` |

## Still outstanding

### LMM still uses `run` as a covariate (HIGH — same finding as §1.1)

`workflow/scripts/fit_lmm.R:232-240`:

```
outcomes <- tibble(
  outcome = c("self_duration", "latency"),
  base_covariates = c(
    "latency + other_duration + run",
    "self_duration + other_duration + run"
  )
)
```

The manuscript Methods (p. 24) still describes the model as

```
self-duration ~ latency + other-duration + EEG(TW, ROI) + (1 | participant)
latency       ~ self-duration + other-duration + EEG(TW, ROI) + (1 | participant)
```

with no `run` term. The `abs_diff` and ERP-baseline issues are gone, so this is the only remaining undeclared covariate in the LMM. Either (a) drop `run` from the formulas, or (b) add one sentence to Methods that conversation block (run) was included as a nuisance covariate. If the published Table 1 numbers were generated with `run` in the model, dropping it could change them — a quick rerun is the safer path.

### Subject-count arithmetic vs `dataset.yaml` (MEDIUM — same finding as §1.2)

The within-paper inconsistency is fixed (34 = 17 dyads ✓, 34 − 2 = 32 ✓). But `configs/dataset.yaml:4-8` still excludes **four** subjects (`sub-001, sub-002, sub-003, sub-032`), while the prose describes only two exclusions ("poor cap placement" and "recording failure"). The BIDS pool is at least sub-001…sub-036 (visible in `project_snapshot.md`), so the most likely explanation is that `sub-001`/`sub-002` are a pilot dyad not counted toward the 34 study participants. If so, please add a sentence to Methods saying so (or to `dataset.yaml` as a comment near `exclude:`); otherwise the numbers don't reconcile.

### Baseline correction wording (LOW — same finding as §1.3)

`configs/preproc.yaml:20-26` still has `baseline: false`, and `analysis/datasets/evoked_dataset.py:310-311` still calls `cond1.average()` with no baseline. The manuscript (p. 22) still says: *"ERPs were linearly detrended and baseline-corrected using the full epoch window (−2200 to +500 ms)."*

Mathematically `detrend=1` over the whole epoch ≈ "baseline-correction over the full window plus linear-trend removal," so the figures and stats are fine. But the words "baseline-corrected" don't quite match the operation. Suggested wording: "ERPs were linearly detrended over the full epoch window (−2200 to +500 ms), which removes both linear trend and DC offset; no separate baseline correction was applied." (Or actually call `epochs.apply_baseline((-2.2, 0.5))` after epoching and keep the current text.)

### Z-scoring of decoding features (LOW — same finding as §1.7)

Manuscript still says "EEG epochs were downsampled to 64 Hz, z-scored, and classified ...". The pipeline z-scores **per channel per time point on the training fold** (via `StandardScaler` inside `make_pipeline`), not per epoch. No leakage; the result is correct. One clarifying sentence in Methods would prevent misreading.

### Code-side housekeeping not yet addressed

These were all flagged in REVIEW.md and are unchanged:

- §2.2 — median split uses strict `<`/`>` (`analysis/selection.py:60-67`); ties at the median are still dropped from both groups.
- §2.3 — `analysis/mixed_effect/eeg_features.py:137` still uses `epochs._data **= 2`. Replace with `epochs.apply_function(lambda x: x ** 2)` or `epochs.get_data() ** 2` to stop touching MNE private state.
- §2.4 — t-values are still packed into `mne.EvokedArray` via `* 1e-6` at four call sites (`viz/figures/erp.py:52, 190, 447, 448`); only line 52 has the explanatory comment.
- §2.7 — ICA fit (find_bads_muscle + ICLabel + the 32.1±6.0 component count) is still entirely outside this repo. Either include a `tools/fit_ica.py` or cite the upstream pipeline explicitly in Methods + README.
- §2.8 — `metadata.py:106` still uses `(origin_t - margin_s <= ref[target_col]) & (ref[target_col] < origin_t + margin_s)` (one-side inclusive); `selection.py:43-44` then refilters with strict bounds. Almost never matters in practice; consider matching the inequalities.
- §2.9 — selection enforces only `self_duration > 0.01`. No upper cap; one pathologically long IPU could dominate the LMM. Worth one sanity print of `max(self_duration)` and a soft upper percentile cut.
- §2.10 — partner inference is still hard-coded to "odd id pairs with id+1, even with id-1" (`preprocessing/metadata.py:228-234`). Documented in the docstring but not config-driven. If the BIDS layout is ever changed, this rule fails silently.
- §3.6 — `eeg_features.py:66-67` still re-filters already-filtered raw inside `_band_power_epochs` for both alpha and beta independently. Cosmetic; just slow.
- §3.7 — `cli/commands/erp.py`, `tfr.py`, and `decoding.py` each still define **two** `_expand_epoch_paths*` helpers (the second is only called via the explicit-config branch). Pick one.
- §3.8 — Each Snakemake rule that runs Python or R still has duplicated `if USE_PY_CONDA_ENV:` / `else:` (and `USE_R_LMM_CONDA_ENV`) branches whose bodies are identical except for the `conda:` directive (`analysis.smk:54`, `stats.smk:52, 156, 238, 303, 347`). Computing `conda` conditionally would halve these rule definitions.

### Minor leftover

- `Library/` is now an empty directory still committed to the tree. Either delete it or add it to `.gitignore`.
- `project_info.py` and `project_snapshot.md` are still at the repo root; consider moving to `tools/` so the top of the repo only shows live entry points.

## Net assessment

The high-impact items from REVIEW.md are largely resolved. The remaining issue that could still affect a published number is `run` as an undeclared LMM covariate — everything else is wording, housekeeping, or code-quality. If `run` is removed (or named in Methods) and the four-vs-two subject-exclusion arithmetic gets one explanatory sentence, the paper and code line up.
