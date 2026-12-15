import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

REQUIRED_LRT_COLUMNS: tuple[str, ...] = (
    "outcome",
    "window",
    "family",
    "roi",
    "lrt_chisq",
)

DEFAULT_EXPORT_DPI = 300
JNEURO_2COL_WIDTH_IN = 17.4 / 2.54


def _fdr_bh(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full_like(p_values, np.nan, dtype=float)
    valid_mask = np.isfinite(p_values)
    p_valid = p_values[valid_mask]
    if p_valid.size == 0:
        return q_values

    order = np.argsort(p_valid)
    p_sorted = p_valid[order]
    n_tests = p_sorted.size
    ranks = np.arange(1, n_tests + 1, dtype=float)
    q_sorted = p_sorted * n_tests / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    q_valid = np.empty_like(p_valid, dtype=float)
    q_valid[order] = q_sorted
    q_values[valid_mask] = q_valid
    return q_values


def _stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value <= 0.001:
        return "***"
    if p_value <= 0.01:
        return "**"
    if p_value <= 0.05:
        return "*"
    return ""


_SUPERSCRIPT_MAP: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "-": "⁻",
    "+": "⁺",
}


def _superscript_int(value: int) -> str:
    return "".join(_SUPERSCRIPT_MAP.get(ch, ch) for ch in str(int(value)))


def _format_p(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        sci = f"{p_value:.2e}"
        mantissa_str, exp_str = sci.split("e", 1)
        exponent = int(exp_str)
        return f"{mantissa_str} x 10{_superscript_int(exponent)}"
    return f"{p_value:.3f}"


def _format_chisq(chisq: float) -> str:
    return "" if not np.isfinite(chisq) else f"{chisq:.2f}"


def _format_beta_se(value: float) -> str:
    return "" if not np.isfinite(value) else f"{value:.3f}"


def _family_label(family: str) -> str:
    key = str(family).strip().lower()
    if key == "mean":
        return "ERP"
    if key == "erp":
        return "ERP"
    if key == "alpha":
        return "Alpha"
    if key == "beta":
        return "Beta"
    return str(family).capitalize()


def _window_label(window: str) -> str:
    return str(window).upper()


def _roi_label(roi: str) -> str:
    roi_str = str(roi)
    return roi_str[:1].upper() + roi_str[1:]


def _outcome_label(value: str) -> str:
    if value in {"self_duration", "duration"}:
        return "Duration"
    if value == "latency":
        return "Latency"
    return str(value)


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Available columns: {list(df.columns)}")


def _ensure_beta_se_columns(df: pd.DataFrame, *, summary_csv_path: Path) -> pd.DataFrame:
    out = df.copy()
    if "beta" in out.columns and "se" in out.columns:
        return out

    out["beta"] = out["beta"] if "beta" in out.columns else np.nan
    out["se"] = out["se"] if "se" in out.columns else np.nan

    fixed_csv = summary_csv_path.with_name("fixed_effects.csv")
    if not fixed_csv.exists():
        return out

    fixed_df = pd.read_csv(fixed_csv)
    required_fixed = {"model_id", "kind", "term", "estimate", "std_error"}
    if not required_fixed.issubset(fixed_df.columns):
        return out

    fixed_key = fixed_df.loc[fixed_df["kind"] == "full", ["model_id", "term", "estimate", "std_error"]].copy()
    fixed_key["merge_key"] = fixed_key["model_id"].astype(str) + "||" + fixed_key["term"].astype(str)

    out["merge_key"] = out["model_id"].astype(str) + "||" + out["predictor"].astype(str)
    out = out.merge(
        fixed_key[["merge_key", "estimate", "std_error"]],
        on="merge_key",
        how="left",
        suffixes=("", "_from_fixed"),
    )
    out["beta"] = out["beta"].where(out["beta"].notna(), out["estimate"])
    out["se"] = out["se"].where(out["se"].notna(), out["std_error"])
    return out.drop(columns=["merge_key", "estimate", "std_error"])


def _ensure_fdr_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "fdr_p" not in out.columns:
        if "lrt_p" not in out.columns:
            out["fdr_p"] = np.nan
        else:
            frames: list[pd.DataFrame] = []
            for _outcome, block in out.groupby("outcome", sort=False, dropna=False):
                block = block.copy()
                block["fdr_p"] = _fdr_bh(block["lrt_p"].to_numpy(dtype=float))
                frames.append(block)
            out = pd.concat(frames, ignore_index=True) if frames else out
    if "fdr_sig" not in out.columns:
        out["fdr_sig"] = [_stars(v) for v in out["fdr_p"].to_numpy(dtype=float)]
    return out


def _models_to_lrt_like(models_df: pd.DataFrame) -> pd.DataFrame:
    required = {"model_id", "kind", "outcome", "predictor", "roi", "window", "family", "AIC"}
    if not required.issubset(models_df.columns):
        raise KeyError(f"models.csv missing required columns: {sorted(required - set(models_df.columns))}")

    base = models_df[models_df["kind"] == "base"].copy()
    full = models_df[models_df["kind"] == "full"].copy()
    merged = full.merge(
        base[["model_id", "AIC"]],
        on="model_id",
        how="left",
        suffixes=("", "_base"),
    )
    merged["lrt_chisq"] = np.nan
    merged["lrt_p"] = np.nan
    merged["delta_AIC"] = merged["AIC"] - merged["AIC_base"]
    merged["beta"] = np.nan
    merged["se"] = np.nan
    return merged[["model_id", "outcome", "predictor", "roi", "window", "family", "lrt_chisq", "lrt_p", "beta", "se", "delta_AIC"]]


@dataclass(frozen=True)
class TableFigure:
    fig: plt.Figure


def _build_empty_figure(message: str, *, font_size: int) -> TableFigure:
    fig, ax = plt.subplots(figsize=(7.0, 1.6))
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=font_size,
        color="#444444",
        wrap=True,
        transform=ax.transAxes,
    )
    fig.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.08)
    return TableFigure(fig=fig)


def _build_table_figure(
    df_all: pd.DataFrame,
    *,
    font_size: int,
    group_border_lw: float,
    cell_lw: float,
) -> TableFigure:
    df_plot = df_all.copy()
    family_order = {"erp": 0, "mean": 0, "alpha": 1, "beta": 2}
    window_order = {"tw1": 0, "tw2": 1}
    roi_order = {"anterior": 0, "posterior": 1}
    outcome_order = {"self_duration": 0, "duration": 0, "latency": 1}

    df_plot["family_rank"] = df_plot["family"].map(family_order).fillna(999).astype(int)
    df_plot["window_rank"] = df_plot["window"].map(window_order).fillna(999).astype(int)
    df_plot["roi_rank"] = df_plot["roi"].map(roi_order).fillna(999).astype(int)
    df_plot["outcome_rank"] = df_plot["outcome"].map(outcome_order).fillna(999).astype(int)
    df_plot["predictor_group"] = [_family_label(family) for family in df_plot["family"]]

    show_p = df_plot["lrt_chisq"].notna().any()
    col_labels = ["Predictor", "TW", "ROI", "β", "SE", "χ²", "FDR p", "Sig."] if show_p else ["Predictor", "TW", "ROI", "β", "SE", "ΔAIC"]
    cell_text: list[list[str]] = []
    row_types: list[str] = []
    row_group_keys: list[str | None] = []

    outcomes = (
        df_plot[["outcome", "outcome_rank"]]
        .drop_duplicates()
        .sort_values(by=["outcome_rank", "outcome"], kind="mergesort")
    )

    for outcome in outcomes["outcome"].tolist():
        block = df_plot[df_plot["outcome"] == outcome].copy()
        if block.empty:
            continue

        block = block.sort_values(by=["family_rank", "window_rank", "roi_rank"], kind="mergesort").reset_index(drop=True)

        cell_text.append([_outcome_label(str(outcome))] + [""] * (len(col_labels) - 1))
        row_types.append("section")
        row_group_keys.append(None)

        predictor_display: list[str] = []
        last_group: str | None = None
        for group in block["predictor_group"]:
            predictor_display.append("" if last_group == group else str(group))
            last_group = str(group)

        for i in range(len(block)):
            base_cells = [
                predictor_display[i],
                _window_label(block.loc[i, "window"]),
                _roi_label(block.loc[i, "roi"]),
                _format_beta_se(float(block.loc[i, "beta"])),
                _format_beta_se(float(block.loc[i, "se"])),
            ]
            if show_p:
                row_cells = base_cells + [
                    _format_chisq(float(block.loc[i, "lrt_chisq"])),
                    _format_p(float(block.loc[i, "fdr_p"])),
                    str(block.loc[i, "fdr_sig"]),
                ]
            else:
                row_cells = base_cells + [_format_chisq(float(block.loc[i, "delta_AIC"]))]

            cell_text.append(row_cells)
            row_types.append("data")
            row_group_keys.append(f"{outcome}::{block.loc[i, 'predictor_group']}")

    n_rows = len(cell_text)
    fig_height_in = max(2.0, 0.17 * (n_rows + 1) + 0.1)
    fig, ax = plt.subplots(figsize=(7.0, fig_height_in))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    if show_p:
        col_widths = [0.18, 0.08, 0.12, 0.12, 0.12, 0.12, 0.18, 0.08]
    else:
        col_widths = [0.24, 0.10, 0.14, 0.14, 0.14, 0.14]

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)

    for (row, col), cell in table.get_celld().items():
        cell.PAD = 0.015
        if col < len(col_widths):
            cell.set_width(col_widths[col])
        cell.set_edgecolor("#cfcfcf")
        cell.set_linewidth(cell_lw)

        if row == 0:
            cell.set_facecolor("#f2f2f2")
            cell.get_text().set_weight("bold")
            cell.PAD = 0.02
        if col == 0:
            cell.get_text().set_ha("left")
        if row > 0 and row_types[row - 1] == "section":
            cell.set_facecolor("#e6ecf5")
            if col == 0:
                cell.get_text().set_weight("bold")
            else:
                cell.get_text().set_text("")
            cell.set_linewidth(max(cell_lw, 1.2))
            cell.set_edgecolor("#5f5f5f")

    group_bounds: list[tuple[int, int]] = []
    group_start: int | None = None
    for idx, key in enumerate(row_group_keys):
        if key is None:
            if group_start is not None:
                group_bounds.append((group_start, idx - 1))
                group_start = None
            continue
        if group_start is None:
            group_start = idx
            continue
        prev_key = row_group_keys[idx - 1]
        if prev_key != key:
            group_bounds.append((group_start, idx - 1))
            group_start = idx
    if group_start is not None:
        group_bounds.append((group_start, len(row_group_keys) - 1))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    n_cols = len(col_labels)
    for start, end in group_bounds:
        table_rows = range(start + 1, end + 2)
        bboxes = [table[row, col].get_window_extent(renderer) for row in table_rows for col in range(n_cols)]
        if not bboxes:
            continue
        bbox = Bbox.union(bboxes)
        (x0, y0) = ax.transAxes.inverted().transform((bbox.x0, bbox.y0))
        (x1, y1) = ax.transAxes.inverted().transform((bbox.x1, bbox.y1))
        rect = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=group_border_lw, edgecolor="black", transform=ax.transAxes, zorder=10)
        ax.add_patch(rect)

    return TableFigure(fig=fig)


def _save_png(fig: plt.Figure, out_png: Path, *, profile_name: str) -> None:
    _ = profile_name
    current_width_in, current_height_in = fig.get_size_inches()
    if current_width_in > 0:
        scale = JNEURO_2COL_WIDTH_IN / current_width_in
        fig.set_size_inches(JNEURO_2COL_WIDTH_IN, current_height_in * scale, forward=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, format="png", dpi=DEFAULT_EXPORT_DPI, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def _render_table(summary_csv: Path, out_png: Path, *, profile_name: str = "jneuro_2col") -> None:
    df = pd.read_csv(summary_csv)

    if set(REQUIRED_LRT_COLUMNS).issubset(df.columns):
        df = _ensure_beta_se_columns(df, summary_csv_path=summary_csv)
        df = _ensure_fdr_columns(df)
        if df.empty:
            fig_out = _build_empty_figure(
                "No LMM comparison rows were available for this export.",
                font_size=10,
            )
            _save_png(fig_out.fig, out_png, profile_name=profile_name)
            return
    else:
        df = _models_to_lrt_like(df)
        if df.empty:
            fig_out = _build_empty_figure(
                "No full-model rows were available for this export.",
                font_size=10,
            )
            _save_png(fig_out.fig, out_png, profile_name=profile_name)
            return

    fig_out = _build_table_figure(
        df,
        font_size=10,
        group_border_lw=2.2,
        cell_lw=0.6,
    )
    _save_png(fig_out.fig, out_png, profile_name=profile_name)


def run(args: argparse.Namespace, cfg) -> None:
    profile_name = getattr(cfg.viz.decoding, "figure_profile", "jneuro_2col")
    _render_table(summary_csv=Path(args.summary_csv), out_png=Path(args.out), profile_name=str(profile_name))


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "viz-lmm-table",
        help="Render the LMM comparison table as an image.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
