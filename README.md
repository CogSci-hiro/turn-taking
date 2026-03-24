# Two Interacting Neural Processes Support Speech Planning during Naturalistic Conversation

This is the repo for paper 'Two Interacting Neural Processes Support Speech Planning during Naturalistic Conversation'
The full pipeline is implemented through Snakemake for easier reproduction

## Current Workflow

```mermaid
flowchart TB
    classDef input fill:#FFF4CC,stroke:#B88700,color:#4A3A00,stroke-width:2px;
    classDef preprocess fill:#DFF3E4,stroke:#2E8B57,color:#123524,stroke-width:2px;
    classDef behavior fill:#D9F0FF,stroke:#1D70B8,color:#0C3552,stroke-width:2px;
    classDef analysis fill:#FDE2E4,stroke:#C94C66,color:#5C1F2D,stroke-width:2px;
    classDef stats fill:#E8DDFF,stroke:#6C4AB6,color:#2E1F57,stroke-width:2px;
    classDef figures fill:#FFE8CC,stroke:#D97706,color:#5A2F00,stroke-width:2px;
    classDef final fill:#E6FFFB,stroke:#0F766E,color:#083B37,stroke-width:2px;

    A["BIDS EEG (.edf/.tsv)<br/>ICA files<br/>IPU annotations"]:::input
    B["downsample"]:::preprocess
    C["reref"]:::preprocess
    D["ica_apply"]:::preprocess
    E["interpolate"]:::preprocess
    F["filter_raw<br/>filtered EEG"]:::preprocess
    G["metadata<br/>metadata.tsv + events.npy"]:::behavior
    H["epoch<br/>epochs-epo.fif"]:::behavior
    I["beh_turn_table<br/>turn_table.csv"]:::behavior

    J["erp"]:::analysis
    K["tfr"]:::analysis
    L["decoding"]:::analysis
    M["mixed_effect<br/>table.csv"]:::analysis

    N["test_erp"]:::stats
    O["test_tfr"]:::stats
    P["test_decoding"]:::stats
    Q["lmm_fit"]:::stats

    R["fig_behavior"]:::figures
    S["fig_erp_timecourse"]:::figures
    T["fig_erp_topos"]:::figures
    U["fig_erp_topomap_svg -> tif"]:::figures
    V["fig_tfr_topomap_svg -> tif"]:::figures
    W["fig_decoding"]:::figures

    X["figures_main"]:::final
    Y["figures_supp"]:::final
    Z["all"]:::final

    A --> B --> C --> D --> E --> F --> G --> H
    G --> I

    H --> J
    H --> K
    H --> L
    H --> M

    J --> N
    K --> O
    L --> P
    M --> Q

    I --> R
    J --> R

    J --> S
    J --> T
    N --> T

    J --> U
    N --> U

    K --> V
    O --> V

    L --> W
    P --> W

    R --> X
    S --> X
    U --> X
    V --> X
    W --> X

    R --> Y
    T --> Y

    I --> Z
    M --> Z
    Q --> Z
    X --> Z
    Y --> Z
```
