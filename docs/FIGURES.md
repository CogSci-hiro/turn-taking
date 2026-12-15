# Manuscript figures

Figure outputs live under `results/v1/figures/`. The stage uses same-build inputs and verifies renderer outputs. The [file inventory](../configs/release_v1_products.yaml) lists exact filenames and empirical export formats.

| Figure | Source and renderer |
| --- | --- |
| 1, 2, 8 | Manually prepared conceptual and study artwork. The editorial stage checks and copies the files in the frozen editorial manifest. |
| 3 | Behavioural event population and audited upcoming speech-act mapping. [Behavioural histograms](../src/turntaking/revision/behavioral_histograms_log_duration.py) |
| 4 | Descriptive TRF-adjusted voltage waveforms with participant-specific splits. [Legacy ERP adapter](../src/turntaking/revision/figure4_pre_review_trf_adjusted.py) |
| 5 | Substantive 2-df joint SPP and MISC/other versus FPP result. [Figure 5 renderer](../src/turntaking/revision/figure5_self_speech_act_voltage_followup.py) |
| 6 | Matched duration-association and alpha/beta predictive comparisons. [Figure 6 renderer](../src/turntaking/revision/figure6_duration_association_alternatives.py) |
| 7 | Deterministic reference duration/latency temporal generalisation and joint-corrected masks. [Pre-review renderer adapter](../scripts/stream_e/replot_run_heldout_decoding_pre_review.py) |
| S1 | Saved ICA, EMG mask and TRF quality-control inputs. [Quality-control renderer](../src/turntaking/revision/supplementary_figure_s1_preprocessing_trf_qc.py) |
| S2 | Conversational-state sensitivity with dyad resampling. [Sensitivity renderer](../src/turntaking/revision/supplementary_figure_s2_conversational_state_sensitivity.py) |
| S3 | Vertical ERP joint plots with the approved display preprocessing. [Legacy joint renderer adapter](../src/turntaking/revision/supplementary_figure_s3_pre_review_erp_joint.py) |
| S4 | Primary-model results including the four-contrast result. [Primary joint display](../src/turntaking/revision/supplementary_figure_s4_primary_joint_grid.py) |
| S5 | Matched voltage associations and speech-act comparisons. [Voltage renderer](../src/turntaking/revision/supplementary_figure_s5_voltage_associations.py) |
| S6 | Partner-act-adjusted duration/latency and the separate binary speech-act decoding analysis. [Decoding sensitivity renderer](../src/turntaking/revision/supplementary_figure_s7_decoding_sensitivity.py) |

The `additional_figures_v1` target renders the alpha/beta predictive-detail figure under `figures/additional/alpha_beta_predictive/v1/`. The module names retain their earlier identifiers so existing source and provenance references can be traced.
