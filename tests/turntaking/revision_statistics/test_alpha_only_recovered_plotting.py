import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from turntaking.revision_statistics.alpha_only_recovered_plotting import (
    COMPARISONS,
    write_figures,
)


def test_recovered_plotting_uses_saved_participant_score_columns(tmp_path, monkeypatch):
    def reject_pyplot_figure(*args, **kwargs):
        raise AssertionError("Batch rendering must not initialise an interactive figure")

    monkeypatch.setattr(plt, "subplots", reject_pyplot_figure)
    participants = pd.DataFrame(
        {
            "candidate": list(COMPARISONS),
            "subject_id": ["sub-004"] * 4,
            "signal": ["log_alpha_power"] * 4,
            "M0": [0.01] * 4,
            "MD": [0.02] * 4,
            "MC": [0.03] * 4,
            "MD_minus_M0": [0.01] * 4,
            "MC_minus_M0": [0.02] * 4,
            "MC_minus_MD": [0.01] * 4,
        }
    )
    mean_maps = {
        "R2_M0": np.zeros((4, 1, 2, 3), dtype=float),
        "MC_minus_MD": np.zeros((4, 1, 2, 3), dtype=float),
    }
    write_figures(tmp_path, participants, mean_maps, ("Fz", "Pz"), np.arange(3) / 64)
    assert (
        tmp_path
        / "aggregate"
        / "figures"
        / "participant_paired_differences__log_alpha_power.png"
    ).is_file()
