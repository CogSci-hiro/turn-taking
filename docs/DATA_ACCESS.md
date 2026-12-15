# Inputs and access

Use the repository’s study-data contact to request the authorised DUET inputs. The source route verifies records supplied by the data custodian. Keep the site and output roots separate. An approval for source software distribution does not grant data or artwork redistribution.

| Resource | Location under the site root | Verification |
| --- | --- | --- |
| Native conversation recordings | `bids/` | Use the frozen recording keys, channels and sidecars. The build reads the rate from each recording. The native EEG inventory contains both 1,024 and 2,048 Hz. |
| Timed utterance and phoneme data | `annotations/ipu_v1/`, `annotations/palign_v1/` | Stable run and event keys identify the exact exports. |
| Audited self and partner acts and linguistic inputs | `bids/derivatives/anais/`, `bids/derivatives/pos_csv/` | Use the frozen annotation coverage and approved event-classification ledger. |
| Frozen phoneme, syllable and related time-aligned feature exports | `features/events/` | Include the recovered export variants in the custodian’s input manifest. The source stage regenerates LM-derived scores from the forced alignments. |
| Prefit ICA and a frozen EMG mask | `prefit_ica/`, `prefit_ica_flat/`, `frozen_prerequisites/emg/` | Use the verified ICA files, EMG policy and mask hashes. |
| Frozen recording and classification bindings | `frozen_prerequisites/turn_v1_site_bindings.json`, `frozen_prerequisites/event_classification/` | The site bindings carry pseudonymous recording selections and configuration values. Preflight checks the exact file hashes. |
| Claire–Mistral | `models/Claire-Mistral-7B-0.1/` | Pin revision `32a4fc6d10ca83de28729a11638a0056762ec508`. The model card lists CC BY-NC-SA 4.0. [Publisher model card](https://huggingface.co/OpenLLM-France/Claire-Mistral-7B-0.1) |
| French Rhapsodie dependencies | `models/stanza/` | Stanza 1.11.1 with the French `rhapsodie_charlm` parser and resource index version 1.11.0. Obtain the component files from Stanza under the applicable model and treebank terms. [Stanza resources](https://stanfordnlp.github.io/stanza/available_models.html) |
| Editorial source assets | `editorial/MANIFEST.json` and referenced files | The manifest pins the artwork for Figures 1, 2 and 8 and the three annotation example tables. |
| Acquisition summary | `frozen_prerequisites/acquisition_cohort.json` and linked approval evidence | The validator checks recruitment, protocol, modality-specific counts, approved-payload SHA-256 and approval-evidence SHA-256. [Validator](../src/turntaking/release/acquisition_cohort.py) |

The acquisition summary covers study enrolment and recordings. The behavioural analysis cohort contains 14,234 turns from 32 participants, and the EEG cohort contains 12,017 events from 31 participants. Those analysis cohorts use separate eligibility rules.

When the acquisition evidence is available, check it from the analysis environment.

```bash
python -m turntaking.release.acquisition_cohort \
  "$TURNTAKING_SOURCE_ROOT/frozen_prerequisites/acquisition_cohort.json"
```

The original CAS pairing implementation, clinical feature implementation, DUET processing and speech-rate comparisons supply methodology provenance. The source workflow uses its own included feature and annotation-processing code with the frozen site inputs. Ancillary historical diagnostics can require additional upstream archives. Model weights, participant-level artifacts and the authorised site manifest are supplied separately from the software.
