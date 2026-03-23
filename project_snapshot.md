# Project Snapshot

- Generated: `2026-03-23T21:01:14+01:00`

- Root: `/Users/hiro/Projects/active/turn-taking`

- Config: `/Users/hiro/Projects/active/turn-taking/workflow/config.yaml`

## Environment

```json
{
  "python": "3.14.0 (v3.14.0:ebf955df7a8, Oct  7 2025, 08:20:14) [Clang 16.0.0 (clang-1600.0.26.6)]",
  "executable": "/Users/hiro/Projects/active/turn-taking/.venv/bin/python",
  "platform": "macOS-26.1-arm64-arm-64bit-Mach-O",
  "cwd": "/Users/hiro/Projects/active/turn-taking"
}
```

## Git

- HEAD: `12a40226f64dc86dc35593e56d0e6c26ef4bc87f`

- Dirty files: `5`

```text
?? .DS_Store
?? data/
?? project_info.py
?? src/turntaking.egg-info/
?? to_integrate/
```

## Snakemake Rules

- `all`
- `analyze_erp`
- `beh_turn_table`
- `decoding`
- `decoding_all`
- `erp`
- `fig_behavior`
- `fig_decoding`
- `fig_erp_timecourse`
- `fig_erp_topomap_svg`
- `fig_erp_topomap_tif`
- `fig_erp_topos`
- `fig_tfr_topomap_svg`
- `fig_tfr_topomap_tif`
- `fig_tfr_topomaps`
- `fig_tfr_topos`
- `figures_main`
- `figures_supp`
- `install_turntaking`
- `lmm_fit`
- `mixed_effect`
- `mixed_effect_all`
- `test_decoding`
- `test_decoding_all`
- `test_erp`
- `test_erp_all`
- `test_tfr`
- `test_tfr_all`
- `tfr`

## Key Config Excerpts

- Top-level keys: `['analysis', 'constraints', 'dataset', 'execution', 'io', 'paths', 'viz']`

- Resolved out_dir: `/Volumes/work-4T/turn-taking-new`

### viz

```yaml
viz:
  erp_timecourse:
    duration_long_fif: /Volumes/work-4T/turn-taking-new/erp/duration/long_ave.fif
    duration_short_fif: /Volumes/work-4T/turn-taking-new/erp/duration/short_ave.fif
    latency_fast_fif: /Volumes/work-4T/turn-taking-new/erp/latency/fast_ave.fif
    latency_slow_fif: /Volumes/work-4T/turn-taking-new/erp/latency/slow_ave.fif
    out_base: /Volumes/work-4T/turn-taking-new/figures/main/F_erp_timecourse.tif
    xlim_ms:
    - -1500
    - 500
    ylim_uv:
    - -2.8
    - 1.9
  behavior:
    duration_offsets_csv: /Volumes/work-4T/turn-taking-new/erp/duration/offsets.csv
    latency_offsets_csv: /Volumes/work-4T/turn-taking-new/erp/latency/offsets.csv
    turn_table_csv: /Volumes/work-4T/turn-taking-new/beh/turn_table.csv
    out_base: /Volumes/work-4T/turn-taking-new/figures/F_behavior
    n_bins: 100
  erp_topo:
    duration_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/erp/duration/cluster_results.hdf5
    latency_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/erp/latency/cluster_results.hdf5
    info_source_fif: /Volumes/work-4T/turn-taking-new/erp/duration/difference_ave.fif
    out_duration: /Volumes/work-4T/turn-taking-new/figures/supp/F_erp_topo_duration.tif
    out_latency: /Volumes/work-4T/turn-taking-new/figures/supp/F_erp_topo_latency.tif
    tmin_s: -2
    tmax_s: 0
    step_ms: 100
    max_cols: 10
    p_threshold: 0.01
  decoding:
    duration_scores_npy: /Volumes/work-4T/turn-taking-new/decoding/erp/duration/scores.npy
    duration_times_npy: /Volumes/work-4T/turn-taking-new/decoding/erp/duration/times.npy
    latency_scores_npy: /Volumes/work-4T/turn-taking-new/decoding/erp/latency/scores.npy
    latency_times_npy: /Volumes/work-4T/turn-taking-new/decoding/erp/latency/times.npy
    duration_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/decoding/erp/duration/cluster_results.hdf5
    latency_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/decoding/erp/latency/cluster_results.hdf5
    out_base: /Volumes/work-4T/turn-taking-new/figures/main/F_decoding
    p_threshold: 0.05
    figure_profile: jneuro_2col
    ymax: 0.65
    lim: 0.04
  erp_topomaps:
    template_svg: workflow/templates/ERP-timeline.svg
    info_source_fif: /Volumes/work-4T/turn-taking-new/erp/duration/difference_ave.fif
    duration_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/erp/duration/cluster_results.hdf5
    latency_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/erp/latency/cluster_results.hdf5
    p_threshold: 0.05
    n_duration_maps: 2
    n_latency_maps: 3
  tfr_topomaps:
    template_svg: workflow/templates/TF-timeline.svg
    info_source_fif: /Volumes/work-4T/turn-taking-new/tfr/duration/alpha/difference_ave.fif
    alpha_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/tfr/duration/alpha/cluster_results.hdf5
    beta_cluster_hdf5: /Volumes/work-4T/turn-taking-new/stats/tfr/duration/beta/cluster_results.hdf5
    p_threshold: 0.05
    n_duration_maps: 2
    n_latency_maps: 3

```

## Repository File Summary

Top 150 files by size (excluding .git/.venv/__pycache__/.snakemake):

| file | size |
|---|---:|
| `figures/supp/F_erp_topo_duration.tif` | 5.3 MB |
| `figures/supp/F_erp_topo_latency.tif` | 5.3 MB |
| `figures/supp/F_erp_topo_duration.eps` | 1.8 MB |
| `figures/supp/F_erp_topo_latency.eps` | 1.8 MB |
| `data/annotations/palign_v1/sub-016_run-1_palign.csv` | 155.9 KB |
| `data/annotations/palign_v1/sub-025_run-2_palign.csv` | 146.3 KB |
| `data/annotations/palign_v1/sub-025_run-7_palign.csv` | 143.3 KB |
| `data/annotations/palign_v1/sub-025_run-1_palign.csv` | 142.9 KB |
| `data/annotations/palign_v1/sub-025_run-3_palign.csv` | 141.4 KB |
| `data/annotations/palign_v1/sub-025_run-6_palign.csv` | 140.3 KB |
| `data/annotations/palign_v1/sub-004_run-6_palign.csv` | 136.2 KB |
| `data/annotations/palign_v1/sub-018_run-8_palign.csv` | 135.7 KB |
| `data/annotations/palign_v1/sub-025_run-8_palign.csv` | 133.8 KB |
| `data/annotations/palign_v1/sub-004_run-8_palign.csv` | 132.0 KB |
| `data/annotations/palign_v1/sub-025_run-4_palign.csv` | 131.4 KB |
| `data/annotations/palign_v1/sub-016_run-2_palign.csv` | 128.6 KB |
| `data/annotations/palign_v1/sub-016_run-6_palign.csv` | 127.2 KB |
| `data/annotations/palign_v1/sub-021_run-8_palign.csv` | 127.1 KB |
| `data/annotations/palign_v1/sub-027_run-4_palign.csv` | 126.5 KB |
| `data/annotations/palign_v1/sub-027_run-6_palign.csv` | 126.1 KB |
| `data/annotations/palign_v1/sub-034_run-1_palign.csv` | 125.9 KB |
| `data/annotations/palign_v1/sub-003_run-7_palign.csv` | 124.4 KB |
| `data/annotations/palign_v1/sub-003_run-5_palign.csv` | 124.2 KB |
| `data/annotations/palign_v1/sub-027_run-8_palign.csv` | 124.0 KB |
| `data/annotations/palign_v1/sub-025_run-5_palign.csv` | 123.8 KB |
| `data/annotations/palign_v1/sub-027_run-2_palign.csv` | 123.7 KB |
| `data/annotations/palign_v1/sub-031_run-2_palign.csv` | 123.6 KB |
| `data/annotations/palign_v1/sub-027_run-5_palign.csv` | 123.3 KB |
| `data/annotations/palign_v1/sub-027_run-3_palign.csv` | 123.3 KB |
| `data/annotations/palign_v1/sub-027_run-7_palign.csv` | 123.2 KB |
| `data/annotations/palign_v1/sub-031_run-1_palign.csv` | 122.5 KB |
| `data/annotations/palign_v1/sub-032_run-8_palign.csv` | 122.3 KB |
| `data/annotations/palign_v1/sub-003_run-3_palign.csv` | 122.0 KB |
| `data/annotations/palign_v1/sub-034_run-8_palign.csv` | 121.7 KB |
| `data/annotations/palign_v1/sub-018_run-6_palign.csv` | 121.5 KB |
| `data/annotations/palign_v1/sub-015_run-3_palign.csv` | 120.8 KB |
| `data/annotations/palign_v1/sub-004_run-4_palign.csv` | 120.7 KB |
| `data/annotations/palign_v1/sub-016_run-7_palign.csv` | 120.2 KB |
| `data/annotations/palign_v1/sub-016_run-5_palign.csv` | 118.9 KB |
| `data/annotations/palign_v1/sub-032_run-4_palign.csv` | 117.9 KB |
| `data/annotations/palign_v1/sub-001_run-1_palign.csv` | 117.5 KB |
| `data/annotations/palign_v1/sub-032_run-3_palign.csv` | 115.2 KB |
| `data/annotations/palign_v1/sub-008_run-1_palign.csv` | 115.0 KB |
| `data/annotations/palign_v1/sub-007_run-3_palign.csv` | 115.0 KB |
| `data/annotations/palign_v1/sub-008_run-7_palign.csv` | 114.7 KB |
| `data/annotations/palign_v1/sub-033_run-5_palign.csv` | 114.3 KB |
| `data/annotations/palign_v1/sub-016_run-4_palign.csv` | 114.0 KB |
| `data/annotations/palign_v1/sub-008_run-5_palign.csv` | 113.7 KB |
| `data/annotations/palign_v1/sub-032_run-7_palign.csv` | 113.7 KB |
| `data/annotations/palign_v1/sub-031_run-6_palign.csv` | 112.7 KB |
| `data/annotations/palign_v1/sub-033_run-4_palign.csv` | 112.3 KB |
| `data/annotations/palign_v1/sub-031_run-7_palign.csv` | 111.7 KB |
| `data/annotations/palign_v1/sub-032_run-5_palign.csv` | 111.4 KB |
| `data/annotations/palign_v1/sub-017_run-7_palign.csv` | 110.8 KB |
| `data/annotations/palign_v1/sub-015_run-4_palign.csv` | 110.5 KB |
| `data/annotations/palign_v1/sub-021_run-6_palign.csv` | 110.4 KB |
| `data/annotations/palign_v1/sub-002_run-1_palign.csv` | 110.3 KB |
| `data/annotations/palign_v1/sub-002_run-7_palign.csv` | 109.9 KB |
| `data/annotations/palign_v1/sub-001_run-3_palign.csv` | 109.8 KB |
| `data/annotations/palign_v1/sub-018_run-4_palign.csv` | 109.5 KB |
| `data/annotations/palign_v1/sub-002_run-6_palign.csv` | 109.5 KB |
| `data/annotations/palign_v1/sub-015_run-8_palign.csv` | 109.4 KB |
| `data/annotations/palign_v1/sub-015_run-5_palign.csv` | 109.1 KB |
| `data/annotations/palign_v1/sub-015_run-7_palign.csv` | 108.8 KB |
| `data/annotations/palign_v1/sub-033_run-7_palign.csv` | 108.5 KB |
| `data/annotations/palign_v1/sub-018_run-2_palign.csv` | 108.5 KB |
| `data/annotations/palign_v1/sub-021_run-2_palign.csv` | 107.8 KB |
| `data/annotations/palign_v1/sub-008_run-8_palign.csv` | 107.0 KB |
| `data/annotations/palign_v1/sub-034_run-2_palign.csv` | 106.9 KB |
| `data/annotations/palign_v1/sub-008_run-4_palign.csv` | 106.8 KB |
| `data/annotations/palign_v1/sub-017_run-5_palign.csv` | 106.8 KB |
| `data/annotations/palign_v1/sub-016_run-8_palign.csv` | 106.7 KB |
| `data/annotations/palign_v1/sub-030_run-8_palign.csv` | 106.4 KB |
| `data/annotations/palign_v1/sub-008_run-6_palign.csv` | 106.2 KB |
| `data/annotations/palign_v1/sub-002_run-2_palign.csv` | 106.2 KB |
| `data/annotations/palign_v1/sub-001_run-2_palign.csv` | 106.0 KB |
| `data/annotations/palign_v1/sub-005_run-5_palign.csv` | 105.4 KB |
| `data/annotations/palign_v1/sub-015_run-6_palign.csv` | 105.2 KB |
| `data/annotations/palign_v1/sub-002_run-4_palign.csv` | 104.8 KB |
| `data/annotations/palign_v1/sub-032_run-2_palign.csv` | 104.7 KB |
| `data/annotations/palign_v1/sub-008_run-2_palign.csv` | 104.6 KB |
| `data/annotations/palign_v1/sub-002_run-5_palign.csv` | 104.3 KB |
| `data/annotations/palign_v1/sub-031_run-8_palign.csv` | 104.2 KB |
| `data/annotations/palign_v1/sub-007_run-6_palign.csv` | 104.1 KB |
| `data/annotations/palign_v1/sub-009_run-5_palign.csv` | 103.9 KB |
| `data/annotations/palign_v1/sub-030_run-3_palign.csv` | 103.7 KB |
| `data/annotations/palign_v1/sub-021_run-3_palign.csv` | 103.3 KB |
| `data/annotations/palign_v1/sub-002_run-8_palign.csv` | 102.9 KB |
| `data/annotations/palign_v1/sub-030_run-7_palign.csv` | 102.9 KB |
| `data/annotations/palign_v1/sub-030_run-6_palign.csv` | 102.9 KB |
| `data/annotations/palign_v1/sub-032_run-6_palign.csv` | 102.7 KB |
| `data/annotations/palign_v1/sub-001_run-4_palign.csv` | 102.5 KB |
| `data/annotations/palign_v1/sub-032_run-1_palign.csv` | 101.8 KB |
| `data/annotations/palign_v1/sub-034_run-7_palign.csv` | 101.0 KB |
| `data/annotations/palign_v1/sub-001_run-5_palign.csv` | 100.1 KB |
| `data/annotations/palign_v1/sub-024_run-5_palign.csv` | 100.0 KB |
| `data/annotations/palign_v1/sub-021_run-7_palign.csv` | 99.9 KB |
| `data/annotations/palign_v1/sub-017_run-3_palign.csv` | 99.9 KB |
| `data/annotations/palign_v1/sub-033_run-6_palign.csv` | 99.8 KB |
| `data/annotations/palign_v1/sub-002_run-3_palign.csv` | 99.7 KB |
| `data/annotations/palign_v1/sub-027_run-1_palign.csv` | 99.6 KB |
| `data/annotations/palign_v1/sub-034_run-6_palign.csv` | 99.5 KB |
| `data/annotations/palign_v1/sub-009_run-4_palign.csv` | 99.0 KB |
| `data/annotations/palign_v1/sub-009_run-3_palign.csv` | 99.0 KB |
| `data/annotations/palign_v1/sub-005_run-8_palign.csv` | 99.0 KB |
| `data/annotations/palign_v1/sub-031_run-5_palign.csv` | 98.7 KB |
| `data/annotations/palign_v1/sub-005_run-6_palign.csv` | 98.7 KB |
| `data/annotations/palign_v1/sub-001_run-8_palign.csv` | 97.7 KB |
| `data/annotations/palign_v1/sub-021_run-5_palign.csv` | 97.5 KB |
| `data/annotations/palign_v1/sub-011_run-4_palign.csv` | 97.4 KB |
| `data/annotations/palign_v1/sub-024_run-4_palign.csv` | 97.4 KB |
| `data/annotations/palign_v1/sub-031_run-4_palign.csv` | 97.0 KB |
| `data/annotations/palign_v1/sub-031_run-3_palign.csv` | 96.9 KB |
| `data/annotations/palign_v1/sub-024_run-1_palign.csv` | 96.5 KB |
| `data/annotations/palign_v1/sub-007_run-7_palign.csv` | 95.9 KB |
| `data/annotations/palign_v1/sub-024_run-3_palign.csv` | 95.9 KB |
| `data/annotations/palign_v1/sub-024_run-2_palign.csv` | 95.9 KB |
| `data/annotations/palign_v1/sub-011_run-6_palign.csv` | 95.8 KB |
| `data/annotations/palign_v1/sub-007_run-2_palign.csv` | 95.6 KB |
| `data/annotations/palign_v1/sub-030_run-4_palign.csv` | 95.6 KB |
| `data/annotations/palign_v1/sub-011_run-8_palign.csv` | 95.4 KB |
| `data/annotations/palign_v1/sub-021_run-4_palign.csv` | 95.1 KB |
| `data/annotations/palign_v1/sub-008_run-3_palign.csv` | 95.1 KB |
| `data/annotations/palign_v1/sub-035_run-2_palign.csv` | 95.1 KB |
| `data/annotations/palign_v1/sub-012_run-7_palign.csv` | 94.8 KB |
| `data/annotations/palign_v1/sub-011_run-2_palign.csv` | 94.5 KB |
| `data/annotations/palign_v1/sub-016_run-3_palign.csv` | 94.4 KB |
| `data/annotations/palign_v1/sub-015_run-2_palign.csv` | 94.0 KB |
| `data/annotations/palign_v1/sub-023_run-6_palign.csv` | 93.8 KB |
| `data/annotations/palign_v1/sub-030_run-5_palign.csv` | 93.2 KB |
| `data/annotations/palign_v1/sub-033_run-3_palign.csv` | 92.8 KB |
| `data/annotations/palign_v1/sub-036_run-6_palign.csv` | 92.1 KB |
| `data/annotations/palign_v1/sub-030_run-1_palign.csv` | 91.9 KB |
| `data/annotations/palign_v1/sub-033_run-8_palign.csv` | 91.8 KB |
| `data/annotations/palign_v1/sub-007_run-8_palign.csv` | 91.7 KB |
| `data/annotations/palign_v1/sub-005_run-2_palign.csv` | 91.6 KB |
| `data/annotations/palign_v1/sub-005_run-7_palign.csv` | 91.5 KB |
| `data/annotations/palign_v1/sub-035_run-1_palign.csv` | 91.4 KB |
| `data/annotations/palign_v1/sub-011_run-5_palign.csv` | 91.2 KB |
| `data/annotations/palign_v1/sub-036_run-3_palign.csv` | 90.9 KB |
| `data/annotations/palign_v1/sub-024_run-8_palign.csv` | 90.7 KB |
| `data/annotations/palign_v1/sub-007_run-5_palign.csv` | 90.2 KB |
| `data/annotations/palign_v1/sub-006_run-1_palign.csv` | 90.0 KB |
| `data/annotations/palign_v1/sub-001_run-6_palign.csv` | 89.8 KB |
| `data/annotations/palign_v1/sub-024_run-7_palign.csv` | 89.6 KB |
| `data/annotations/palign_v1/sub-006_run-3_palign.csv` | 89.0 KB |
| `data/annotations/palign_v1/sub-011_run-1_palign.csv` | 88.3 KB |
| `data/annotations/palign_v1/sub-009_run-2_palign.csv` | 88.1 KB |
| `data/annotations/palign_v1/sub-024_run-6_palign.csv` | 87.8 KB |
| `data/annotations/palign_v1/sub-020_run-7_palign.csv` | 87.2 KB |

## Output Artifact Inventory

_out_dir does not exist: `/Volumes/work-4T/turn-taking-new`_


## pip freeze

```text
cairocffi==1.7.1
CairoSVG==2.9.0
certifi==2026.2.25
cffi==2.0.0
charset-normalizer==3.4.6
contourpy==1.3.3
cssselect2==0.9.0
cycler==0.12.1
decorator==5.2.1
defusedxml==0.7.1
fonttools==4.62.1
h5py==3.16.0
idna==3.11
Jinja2==3.1.6
kiwisolver==1.5.0
lazy-loader==0.5
MarkupSafe==3.0.3
matplotlib==3.10.8
mne==1.11.0
numpy==2.4.3
packaging==26.0
pandas==3.0.1
pillow==12.1.1
platformdirs==4.9.4
pooch==1.9.0
pyarrow==23.0.1
pycparser==3.0
pyparsing==3.3.2
python-dateutil==2.9.0.post0
PyYAML==6.0.3
requests==2.32.5
scipy==1.17.1
seaborn==0.13.2
six==1.17.0
tinycss2==1.5.1
tqdm==4.67.3
turntaking==0.0.0
urllib3==2.6.3
webencodings==0.5.1
```