# TURN

TURN analyses pre-response EEG recorded from both speakers during face-to-face French Diapix conversations. The revised workflow examines how pre-onset voltage and spectral power relate to the upcoming turn’s duration, signed latency and speech act.

## Versions and citation

[**v0.0.0 · Archived pre-review implementation**](https://github.com/CogSci-hiro/turn-taking/releases/tag/v0.0.0) preserves the source at `374e2aa93e49815e7b12ac5fb1684966038f99e1`. Source preservation was verified. Exact reproduction of the historical figures remains unverified because the original execution environment and input linkage are incomplete.

**v1.0.0 · Revised manuscript analysis pipeline** implements the analyses for *Pre-response Neural Dynamics Relate to Upcoming Turn Properties during Dialogue*. Cite the software tag and the associated reviewed preprint by Hiroyoshi Yamasaki, Philippe Blache and Daniele Schön, *Two Interacting Neural Processes Support Speech Planning during Naturalistic Conversation*. Use the revised article citation when its identifier is assigned. [eLife Reviewed Preprint v1](https://doi.org/10.7554/eLife.112046.1) · [bioRxiv preprint](https://doi.org/10.64898/2026.05.06.723165) · [Software citation](CITATION.cff)

## Install

The verified analysis environment used Apple Silicon macOS, Python 3.13.12, Snakemake 9.17.2 and R 4.5.3 with lme4 2.0-1. Install Git, Cairo, Python and a Conda-compatible environment manager. Use the repository root for installation and commands.

```bash
git clone https://github.com/CogSci-hiro/turn-taking.git
cd turn-taking
git fetch origin tag v0.0.0
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/python-macos-arm64.lock.txt
python -m pip install --no-deps -e .
conda env create --prefix "$PWD/.venv-lm" --file workflow/envs/lm-v1.yaml
conda env create --prefix "$PWD/.venv-r" --file workflow/envs/r-lmm-v1.yaml
export PATH="$PWD/.venv-r/bin:$PATH"
python -m pytest -q -m 'not archived_reference'
```

The language model uses Python 3.14.0, Torch 2.11.0, Apple MPS and the frozen model configuration. Other platforms and scoring backends require numerical parity checks. The Python lock captures the package versions observed in production. A clone needs Git objects from `v0.0.0` for the pinned renderers. [Environment files](workflow/envs/) · [External inputs and model terms](docs/DATA_ACCESS.md)

## Stage the inputs

Obtain authorised access through the corresponding author or study data custodian. Stage the source material and frozen prerequisites under a separate read-only site root. The release tree contains analysis code and synthetic test fixtures.

```text
site/
  bids/                                 EEG, EMG, audio, sidecars and annotation derivatives
  annotations/ipu_v1/ and palign_v1/       IPU boundaries and forced alignments
  features/events/                       frozen time-aligned feature exports
  prefit_ica/ and prefit_ica_flat/         verified ICA solutions
  models/Claire-Mistral-7B-0.1/           pinned publisher snapshot
  models/stanza/                         French Rhapsodie Stanza resources
  frozen_prerequisites/
    turn_v1_site_bindings.json           checksum-verified recording selectors and overrides
    emg/ and event_classification/       approved local mask, policy and audited classification
    acquisition_cohort.json             approved aggregate with linked approval evidence
  editorial/                            frozen artwork, example tables and checksum manifest
```

```bash
export TURNTAKING_SOURCE_ROOT=/path/to/authorized/site
export TURNTAKING_PRETRAINED_ICA_ROOT="$TURNTAKING_SOURCE_ROOT/prefit_ica_flat"
export TURNTAKING_MODEL_ROOT="$TURNTAKING_SOURCE_ROOT/models/Claire-Mistral-7B-0.1"
```

The source workflow uses native recording sample rates, pinned site bindings and same-build inputs for the downstream analyses. The CAS annotation-definition and pairing-code fingerprints are recorded in the source tree. Historical plotters resolve from this clone. [Input inventory and access](docs/DATA_ACCESS.md)

## Run

From the repository root, preview the complete release and then run it.

```bash
snakemake --cores 8 --configfile configs/release_v1.yaml --dry-run
snakemake --cores 8 --configfile configs/release_v1.yaml
```

The default target requests all 130 manuscript products. The `all_v1_science` target requests the 128 acquisition-independent products. The full target also validates the approved acquisition summary and produces `tables/acquisition_cohort.json` and `MANUSCRIPT_PRODUCTS.json`. The latter inventories the outputs with SHA-256 digests.

Use `additional_figures_v1` for the separate alpha/beta predictive-detail figure. The alpha/beta model comparisons used in Figure 6 are part of the default run. Figure 7 contains the reference duration and latency results, and Supplementary Figure S6 contains the decoding sensitivity results. [Product manifest](configs/release_v1_products.yaml) · [Figure-to-renderer map](docs/FIGURES.md)

Resume with the same site, checkout, environment and output root. Pass `--rerun-incomplete` after an interrupted Snakemake job. The source stages validate pinned input hashes and atomically saved checkpoints before reuse. Archive an existing result root before switching implementation versions. The eight-core option controls workflow scheduling. The main decoding stages use one worker for the reference and up to four workers for partner-act sensitivity with one numerical thread per worker. The longest resumed scientific invocation on the verification Mac took about 50 hours. Allow for several days and the storage for continuous signals, epochs and resampling checkpoints. Storage and runtime depend on which outputs already exist.

## Outputs and methods

- `workflow/` contains the Snakemake entry point, stage rules and environments. `configs/` defines the source workflow, frozen scientific settings and declared products.
- `src/turntaking/` and `scripts/` contain preprocessing, analysis, verification and rendering. `tests/` includes synthetic regression cases.
- `results/v1/` receives computed tables, figures, model and decoding summaries, source-stage receipts and resolved configs. Keep this directory private. It contains intermediate records and fitted objects.
- The behavioural analysis fits three participant-random-intercept REML models with signed latency and natural-log durations in seconds. Its self-duration cutoff is at least 100 ms. Figure 3 and the EEG analyses retain their separate frozen eligibility rules.
- The EEG workflow uses cross-validated nuisance TRFs, mass-univariate mixed-effects analyses and dyad-level resampling with TFCE where specified. Figure 5 reports the substantive 2-df speech-act test. Supplementary Figure S4 reports the separate primary-model tests. The resampling plans, time windows and tested restrictions are versioned with the source.
- Run-held-out decoding uses deterministic dual-capable `LinearSVC` with its frozen objective, folds, tolerance and regularisation, a recorded seed and convergence-required retries. The duration/latency reference and partner-act sensitivity have separate joint-corrected masks. The two-condition speech-act analysis in S6 uses its own outcome metric and cohort.

Manual conceptual artwork and the annotation example tables are copied from the approved editorial manifest. Empirical plots are generated from saved statistics and verified arrays. [Figure registry and formats](docs/FIGURES.md) · [Scientific validation](docs/VERIFICATION.md)

## Licensing and access

The article, TURN software, study data, manual artwork and model resources have separate terms. Check the code licensing status and the provider terms for each external resource before redistribution. [Licensing](docs/LICENSING.md) · [Data access](docs/DATA_ACCESS.md)
