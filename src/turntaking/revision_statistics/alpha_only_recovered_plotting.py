"""Post-freeze plotting repair for the recovered alpha-only comparison.

The fitted-analysis module is hash-frozen into every fold checkpoint.  This
helper corrects only its aggregate plotting schema without changing any fit,
score, sufficient statistic, bootstrap value, or checkpoint signature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


COMPARISONS = (
    "self_speech_act",
    "content_word_count",
    "total_surprisal",
    "mean_dependency_length",
)
SIGNALS = ("log_alpha_power",)


def write_figures(
    output: Path,
    participants: pd.DataFrame,
    mean_maps: Mapping[str, np.ndarray],
    channels: Sequence[str],
    times: np.ndarray,
) -> None:
    root = output / "aggregate" / "figures"
    root.mkdir(parents=True, exist_ok=True)
    labels = {
        "M0": "BASE R²",
        "MD": "duration R²",
        "MC": "alternative R²",
        "MD_minus_M0": "duration − BASE",
        "MC_minus_M0": "alternative − BASE",
        "MC_minus_MD": "alternative − duration",
    }
    map_labels = {
        **labels,
        "R2_M0": labels["M0"],
        "R2_MD": labels["MD"],
        "R2_MC": labels["MC"],
    }
    for signal in SIGNALS:
        figure = Figure(figsize=(12, 9))
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2, sharey=True)
        for axis, candidate in zip(axes.flat, COMPARISONS, strict=True):
            subset = participants.loc[
                participants.candidate.eq(candidate) & participants.signal.eq(signal)
            ]
            positions = np.arange(len(labels))
            for _, row in subset.iterrows():
                points = [row[name] for name in labels]
                axis.plot(positions, points, color="0.75", linewidth=0.5, alpha=0.7)
                axis.scatter(positions, points, s=8, color="#2f6690", alpha=0.75)
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_xticks(positions, [labels[name] for name in labels], rotation=25)
            axis.set_title(candidate.replace("_", " "))
        axes[0, 0].set_ylabel("Participant full-domain R² / paired ΔR²")
        axes[1, 0].set_ylabel("Participant full-domain R² / paired ΔR²")
        figure.suptitle("Alpha-only held-out scores and paired differences")
        figure.tight_layout()
        for extension in ("png", "pdf", "svg"):
            figure.savefig(
                root / f"participant_paired_differences__{signal}.{extension}", dpi=300
            )
        figure.clear()

    for map_name, maps in mean_maps.items():
        figure = Figure(figsize=(18, 4.5))
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 4, sharex=True, sharey=True)
        limit = max(float(np.max(np.abs(maps[:, 0]))), np.finfo(float).eps)
        for comparison_index, comparison in enumerate(COMPARISONS):
            axis = axes[comparison_index]
            values = maps[comparison_index, 0]
            image = axis.imshow(
                values,
                aspect="auto",
                origin="upper",
                extent=(times[0], times[-1], len(channels) - 0.5, -0.5),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            axis.set_title(comparison.replace("_", " "))
            axis.set_xlabel("Time (s)")
            if comparison_index == 0:
                axis.set_ylabel("Channel index")
            figure.colorbar(image, ax=axis, fraction=0.035, pad=0.02)
        figure.suptitle(
            f"Equal-participant mean log-alpha {map_labels[map_name]} map; shared scale"
        )
        figure.tight_layout()
        for extension in ("png", "pdf", "svg"):
            figure.savefig(root / f"full_domain_maps__{map_name}.{extension}", dpi=300)
        figure.clear()
