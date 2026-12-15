"""ERP-related figures."""

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib as mpl
import mne
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

from turntaking.viz._style import (
    FACE_COLOR,
    MARKER_SIZE,
    TITLE_FONT_SIZE,
    WIDTH,
    DURATION_COLOR_1,
    DURATION_COLOR_2,
    LATENCY_COLOR_1,
    LATENCY_COLOR_2,
    SMALLER_MARKER_SIZE,
    save_figure
)
from .._utils import _get_mask
from ..components.electrodes import _plot_selection_electrode_time_course


def plot_topo_selection(
    t: np.ndarray,
    p: np.ndarray,
    cluster: List[Tuple],
    info: mne.Info,
    data_tmin: float,
    time: float,
    p_threshold: float = 0.01,
    lim_val: float | None = None,
    *,
    figure_profile: str = "jneuro_1col",
    save_basepath: str | Path | None = None,
) -> Tuple[plt.Figure, float]:

    # Make significance masks
    mask = _get_mask(t, p, cluster, p_threshold)

    # Get the largest absolute t value as the limit
    if lim_val is None:
        lim_val = max(t.max(), abs(t.min()))

    # Convert to MNE evoked: crop the margin
    t = mne.EvokedArray(t.T * 1e-6, info, tmin=data_tmin)  # µV t-values → V for MNE topomap

    # Plot topographies
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))

    mask_params = {
        "marker": "o",
        "markerfacecolor": FACE_COLOR,
        "markeredgecolor": "k",
        "linewidth": 0,
        "markersize": MARKER_SIZE,
    }
    t.plot_topomap(
        axes=ax,
        times=[time],
        colorbar=False,
        show=False,
        mask=mask.T,
        vlim=(-lim_val, lim_val),
        time_unit="ms",
        time_format="",
        mask_params=mask_params,
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    _maybe_save(fig, save_basepath=save_basepath, figure_profile=figure_profile)
    return fig, lim_val


# =============================================================================
# Topomap grid (generic: ERP/TFR)
# =============================================================================
def _make_step_times_s_and_labels_ms(
    evoked: mne.Evoked,
    *,
    tmin_s: float,
    tmax_s: float,
    step_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return snapped times (seconds) for plotting and clean labels (ms) for display.
    """
    if step_ms <= 0:
        raise ValueError(f"step_ms must be > 0, got {step_ms}.")

    req_tmin_s, req_tmax_s = _clip_time_range_to_evoked(evoked, tmin_s=tmin_s, tmax_s=tmax_s)

    # clean grid in ms (no weird decimals)
    tmin_ms = req_tmin_s * 1e3
    tmax_ms = req_tmax_s * 1e3
    grid_ms = np.arange(tmin_ms, tmax_ms + 0.5 * step_ms, step_ms)

    # snap to sample indices
    t0 = float(evoked.times[0])
    sfreq = float(evoked.info["sfreq"])
    idx = np.round((grid_ms / 1e3 - t0) * sfreq).astype(int)
    idx = np.clip(idx, 0, len(evoked.times) - 1)

    # de-duplicate (snapping can collapse neighbors); keep first occurrence label
    keep = np.concatenate(([True], idx[1:] != idx[:-1]))
    idx = idx[keep]
    grid_ms = grid_ms[keep]

    times_s = evoked.times[idx].astype(float)

    # make labels *exact* multiples of step_ms (avoids 1699)
    labels_ms = np.round(grid_ms / step_ms) * step_ms

    return times_s, labels_ms.astype(int)


def plot_stat_topomaps_grid(
    *,
    stat: np.ndarray,
    mask: Optional[np.ndarray],
    info: mne.Info,
    data_tmin: float,
    tmin: float,
    tmax: float,
    step_ms: float,
    title: str,
    lim_val: float | None = None,
    max_cols: int = 10,
    cmap: str = "RdBu_r",
    cbar_label: str = "t values",
    time_unit: str = "ms",
    time_format: str = "%0.0f ms",
    mask_marker_size: float = SMALLER_MARKER_SIZE,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
    time_fontsize: float = 6
) -> plt.Figure:
    """
    Generic grid plotter for topomap time series (ERP/TFR compatible).

    Parameters
    ----------
    stat
        Array of shape (n_times, n_channels), typically t-values.
    mask
        Boolean array of shape (n_times, n_channels) or None.
        NOTE: this supports only a single marker style. If you want different
        clusters to have different markers, pass cluster identities and overlay
        markers (see extension note below).
    info
        MNE Info with montage.
    data_tmin
        Start time (seconds) corresponding to stat[0, :].
    tmin, tmax
        Requested time window (seconds) to display.
    step_ms
        Step size in milliseconds.
    title
        Figure title.
    lim_val
        If None, uses max abs(stat).
    max_cols
        Max number of columns before wrapping.
    """

    if stat.ndim != 2:
        raise ValueError(f"stat must be 2D (n_times, n_channels), got shape={stat.shape}.")
    n_times, n_ch = stat.shape

    if mask is not None and mask.shape != stat.shape:
        raise ValueError(f"mask must match stat shape. stat={stat.shape}, mask={mask.shape}")

    if step_ms <= 0:
        raise ValueError(f"step_ms must be > 0, got {step_ms}")

    # Color limits
    if lim_val is None:
        lim_val = float(np.max(np.abs(stat)))
    lim_val = float(lim_val)

    # MNE expects (n_channels, n_times) in Volts for EvokedArray
    evoked = mne.EvokedArray(stat.T * 1e-6, info, tmin=float(data_tmin))

    times_s, labels_ms = _make_step_times_s_and_labels_ms(evoked, tmin_s=tmin, tmax_s=tmax, step_ms=step_ms)
    if times_s.size == 0:
        raise ValueError("No time points selected after clipping/snapping. Check tmin/tmax/step_ms.")

    # Wrap into grid
    n_maps = int(times_s.size)
    n_cols = int(min(max_cols, n_maps))
    n_rows = int(np.ceil(n_maps / n_cols))

    # Figure size: keep panels big; width grows with columns, height with rows
    # You can tune these constants, but this is a sane starting point.
    panel_w = 1.35
    panel_h = 1.35
    cbar_col_w = 0.55  # inches-ish worth of space, controlled by GridSpec ratio below

    fig_w = max(9.0, panel_w * n_cols + cbar_col_w)
    fig_h = max(5.0, panel_h * n_rows + 0.8)

    fig = plt.figure(figsize=(fig_w, fig_h))

    # Dedicated colorbar column keeps topomaps from shrinking
    gs = GridSpec(
        n_rows,
        n_cols + 1,
        figure=fig,
        width_ratios=[1.0] * n_cols + [0.08],  # last column is narrow colorbar
        wspace=0.05,
        hspace=0.10,
    )

    axes_flat: list[plt.Axes] = []
    for r in range(n_rows):
        for c in range(n_cols):
            axes_flat.append(fig.add_subplot(gs[r, c]))

    cbar_ax = fig.add_subplot(gs[:, -1])

    # Hide unused axes
    for ax in axes_flat[n_maps:]:
        ax.set_visible(False)

    mask_params = {
        "marker": "o",
        "markerfacecolor": FACE_COLOR,
        "markeredgecolor": "k",
        "linewidth": 0,
        "markersize": float(mask_marker_size),
    }

    # Draw topomaps (no built-in colorbar; we add our own in cbar_ax)
    evoked.plot_topomap(
        axes=axes_flat[:n_maps],
        times=times_s,
        colorbar=False,
        show=False,
        mask=None if mask is None else mask.T,  # MNE expects (n_channels, n_times)
        vlim=(-lim_val, lim_val),
        time_unit=time_unit,
        time_format=time_format,
        mask_params=mask_params,
        cmap=cmap,
    )

    for ax, label_ms in zip(axes_flat[:n_maps], labels_ms):
        ax.set_title("")
        ax.text(
            0.5, 1.2,
            f"{label_ms:d} ms",
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=time_fontsize,
            color="0.2",
            zorder=20,
        )

    for ax in axes_flat[:n_maps]:
        ax.title.set_fontsize(time_fontsize)

    fig.suptitle(title)

    # Our dedicated, slim colorbar
    norm = mpl.colors.Normalize(vmin=-lim_val, vmax=lim_val)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(cbar_label, rotation=270, labelpad=14)
    cbar.ax.tick_params(labelsize=8)

    _maybe_save(fig, save_basepath=save_basepath, figure_profile=figure_profile)
    return fig


def _plot_topomap_series(
    *,
    evoked: mne.Evoked,
    axes: list[plt.Axes],
    times_s: np.ndarray,
    mask: Optional[np.ndarray],
    lim_val: float,
    time_unit: str,
    time_format: str,
    mask_marker_size: float,
    cmap: str,
) -> None:
    evoked.plot_topomap(
        axes=axes,
        times=times_s,
        colorbar=False,
        show=False,
        mask=None if mask is None else mask.T,
        vlim=(-lim_val, lim_val),
        time_unit=time_unit,
        time_format=time_format,
        mask_params={
            "marker": "o",
            "markerfacecolor": FACE_COLOR,
            "markeredgecolor": "k",
            "linewidth": 0,
            "markersize": float(mask_marker_size),
        },
        cmap=cmap,
    )


def _annotate_topomap_times(
    axes: list[plt.Axes],
    *,
    labels_ms: np.ndarray,
    time_fontsize: float,
) -> None:
    for ax, label_ms in zip(axes, labels_ms):
        ax.set_title("")
        ax.text(
            0.5,
            1.2,
            f"{label_ms:d} ms",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=time_fontsize,
            color="0.2",
            zorder=20,
        )
    for ax in axes:
        ax.title.set_fontsize(time_fontsize)


def _add_topomap_colorbar(
    fig: plt.Figure,
    *,
    cbar_ax: plt.Axes,
    lim_val: float,
    cmap: str,
    cbar_label: str,
) -> None:
    norm = mpl.colors.Normalize(vmin=-lim_val, vmax=lim_val)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(cbar_label, rotation=270, labelpad=14)
    cbar.ax.tick_params(labelsize=8)


# =============================================================================
# ERP wrappers: separate figures
# =============================================================================
def plot_erp_topo_duration(
    duration_t: np.ndarray,
    duration_p: np.ndarray,
    duration_cluster: List[Tuple],
    info: mne.Info,
    data_tmin: float,
    tmin: float,
    tmax: float,
    step_ms: float,
    p_threshold: float = 0.01,
    *,
    max_cols: int = 10,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> plt.Figure:
    mask = _get_mask(duration_t, duration_p, duration_cluster, p_threshold)
    lim_val = float(np.max(np.abs(duration_t)))
    return plot_stat_topomaps_grid(
        stat=duration_t,
        mask=mask,
        info=info,
        data_tmin=data_tmin,
        tmin=tmin,
        tmax=tmax,
        step_ms=step_ms,
        title="ERP topographies (Duration)",
        lim_val=lim_val,
        max_cols=max_cols,
        figure_profile=figure_profile,
        save_basepath=save_basepath,
    )


def plot_erp_topo_latency(
    latency_t: np.ndarray,
    latency_p: np.ndarray,
    latency_cluster: List[Tuple],
    info: mne.Info,
    data_tmin: float,
    tmin: float,
    tmax: float,
    step_ms: float,
    p_threshold: float = 0.01,
    *,
    max_cols: int = 10,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> plt.Figure:
    mask = _get_mask(latency_t, latency_p, latency_cluster, p_threshold)
    lim_val = float(np.max(np.abs(latency_t)))
    return plot_stat_topomaps_grid(
        stat=latency_t,
        mask=mask,
        info=info,
        data_tmin=data_tmin,
        tmin=tmin,
        tmax=tmax,
        step_ms=step_ms,
        title="ERP topographies (Latency)",
        lim_val=lim_val,
        max_cols=max_cols,
        figure_profile=figure_profile,
        save_basepath=save_basepath,
    )


def plot_erp_topo_combined(
    *,
    duration_t: np.ndarray,
    duration_p: np.ndarray,
    duration_cluster: List[Tuple],
    latency_t: np.ndarray,
    latency_p: np.ndarray,
    latency_cluster: List[Tuple],
    info: mne.Info,
    data_tmin: float,
    tmin: float,
    tmax: float,
    step_ms: float,
    p_threshold: float = 0.01,
    max_cols: int = 10,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> plt.Figure:
    duration_mask = _get_mask(duration_t, duration_p, duration_cluster, p_threshold)
    latency_mask = _get_mask(latency_t, latency_p, latency_cluster, p_threshold)
    lim_val = float(max(np.max(np.abs(duration_t)), np.max(np.abs(latency_t))))

    duration_evoked = mne.EvokedArray(duration_t.T * 1e-6, info, tmin=float(data_tmin))
    latency_evoked = mne.EvokedArray(latency_t.T * 1e-6, info, tmin=float(data_tmin))
    times_s, labels_ms = _make_step_times_s_and_labels_ms(duration_evoked, tmin_s=tmin, tmax_s=tmax, step_ms=step_ms)
    if times_s.size == 0:
        raise ValueError("No time points selected after clipping/snapping. Check tmin/tmax/step_ms.")

    latency_times_s, latency_labels_ms = _make_step_times_s_and_labels_ms(
        latency_evoked, tmin_s=tmin, tmax_s=tmax, step_ms=step_ms
    )
    if latency_times_s.shape != times_s.shape or not np.allclose(latency_times_s, times_s):
        raise ValueError("Duration and latency topomap times do not align.")
    if not np.array_equal(latency_labels_ms, labels_ms):
        raise ValueError("Duration and latency topomap labels do not align.")

    n_maps = int(times_s.size)
    n_cols = int(min(max_cols, n_maps))
    n_rows = int(np.ceil(n_maps / n_cols))
    fig_w = max(9.0, 1.35 * n_cols + 0.9)
    fig_h = max(8.5, 2.4 * n_rows + 1.8)
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.0, 0.08],
        hspace=0.22,
        wspace=0.05,
    )

    def _plot_row(evoked: mne.Evoked, mask: np.ndarray | None, row: int, panel: str, label: str) -> None:
        row_gs = outer[row, 0].subgridspec(n_rows, n_cols, wspace=0.05, hspace=0.12)
        axes_flat = [fig.add_subplot(row_gs[r, c]) for r in range(n_rows) for c in range(n_cols)]
        draw_axes = axes_flat[:n_maps]
        for ax in axes_flat[n_maps:]:
            ax.set_visible(False)
        evoked.plot_topomap(
            axes=draw_axes,
            times=times_s,
            colorbar=False,
            show=False,
            mask=None if mask is None else mask.T,
            vlim=(-lim_val, lim_val),
            time_unit="ms",
            time_format="%0.0f ms",
            mask_params={
                "marker": "o",
                "markerfacecolor": FACE_COLOR,
                "markeredgecolor": "k",
                "linewidth": 0,
                "markersize": float(SMALLER_MARKER_SIZE),
            },
            cmap="RdBu_r",
        )
        _annotate_topomap_times(draw_axes, labels_ms=labels_ms, time_fontsize=6)
        _place_sequence_panel_label(fig, draw_axes[0], f"({panel}) {label}")

    _plot_row(duration_evoked, duration_mask, 0, "A", "duration")
    _plot_row(latency_evoked, latency_mask, 1, "B", "latency")
    cbar_slot_ax = fig.add_subplot(outer[:, 1])
    cbar_ax = _compact_colorbar_axis(fig, cbar_slot_ax)
    _add_topomap_colorbar(fig, cbar_ax=cbar_ax, lim_val=lim_val, cmap="RdBu_r", cbar_label="t values")
    _maybe_save(fig, save_basepath=save_basepath, figure_profile=figure_profile)
    return fig


def plot_electrode_time_course(
    long_list: List[mne.Evoked],
    short_list: List[mne.Evoked],
    fast_list: List[mne.Evoked],
    slow_list: List[mne.Evoked],
    xmin: float = -1500,
    xmax: float = 500,
    ymin: float = -2.8,
    ymax: float = 1.9,
    *,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> plt.Figure:
    """
    Plot time course of ERP amplitudes for Fz and Pz for duration/latency comparison
    """

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 0.78))

    _plot_selection_electrode_time_course(
        long_list,
        short_list,
        axes[0, 0],
        electrode="Fz",
        label_1="long",
        label_2="short",
        color_1=DURATION_COLOR_1,
        color_2=DURATION_COLOR_2,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        y_large_label="Fz",
        title="Duration",
        xlabel="Time (ms)",
        ylabel="Amplitude ($\\mu$V)",
    )

    _plot_selection_electrode_time_course(
        long_list,
        short_list,
        axes[1, 0],
        electrode="Pz",
        label_1="long",
        label_2="short",
        color_1=DURATION_COLOR_1,
        color_2=DURATION_COLOR_2,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        y_large_label="Pz",
        title=None,
        xlabel="Time (ms)",
        ylabel="Amplitude ($\\mu$V)",
    )

    _plot_selection_electrode_time_course(
        fast_list,
        slow_list,
        axes[0, 1],
        electrode="Fz",
        label_1="fast",
        label_2="slow",
        color_1=LATENCY_COLOR_1,
        color_2=LATENCY_COLOR_2,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        title="Latency",
        xlabel="Time (ms)",
        ylabel="Amplitude ($\\mu$V)",
    )

    _plot_selection_electrode_time_course(
        fast_list,
        slow_list,
        axes[1, 1],
        electrode="Pz",
        label_1="fast",
        label_2="slow",
        color_1=LATENCY_COLOR_1,
        color_2=LATENCY_COLOR_2,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        title=None,
        xlabel="Time (ms)",
        ylabel="Amplitude ($\\mu$V)",
    )

    # After all panels are drawn
    fig.align_ylabels(axes[:, 0])  # aligns left-column ylabels

    fig.subplots_adjust(
        left=0.18,
        right=0.98,
        bottom=0.10,
        top=0.92,
        wspace=0.25,
        hspace=0.25,
    )

    _maybe_save(fig, save_basepath=save_basepath, figure_profile=figure_profile)
    return fig


def plot_latency_erp_with_histograms(
    fast_list: List[mne.Evoked],
    slow_list: List[mne.Evoked],
    df: pd.DataFrame,
    ymax: float = 2000,
    *,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> plt.Figure:
    """
    Plot time course of latency ERP comparison for two electrodes Fz/Pz together with speech offset histogram
    """

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * 0.5))
    fig.suptitle("Latency effect and histogram")

    _plot_selection_electrode_time_course(
        fast_list,
        slow_list,
        axes[0],
        electrode="Fz",
        label_1="fast",
        label_2="slow",
        color_1=LATENCY_COLOR_1,
        color_2=LATENCY_COLOR_2,
        xmin=-1500,
        xmax=500,
        ymin=-2.8,
        ymax=2.8,
        title="Fz",
        xlabel="Time (ms)",
        ylabel="Amplitude ($\\mu$V)",
        legend=False,
    )

    ax0 = axes[0].twinx()

    # IMPORTANT: avoid mutating caller's DataFrame in-place
    latency_df = df.copy()
    latency_df["latency"] = -latency_df["latency"] * 1e3

    sns.histplot(latency_df, x="latency", hue="condition", ax=ax0, palette=[LATENCY_COLOR_1, LATENCY_COLOR_2])
    axes[0].legend()

    legend = ax0.legend()
    legend.remove()

    ax0.set_ylim(0, ymax)
    ax0.set_yticks([])
    ax0.set_ylabel("")

    _plot_selection_electrode_time_course(
        fast_list,
        slow_list,
        axes[1],
        electrode="Pz",
        label_1="fast",
        label_2="slow",
        color_1=LATENCY_COLOR_1,
        color_2=LATENCY_COLOR_2,
        xmin=-1500,
        xmax=500,
        ymin=-2.8,
        ymax=2.8,
        title="Pz",
        xlabel="Time (ms)",
        ylabel="Amplitude ($\\mu$V)",
        legend=False,
    )

    ax1 = axes[1].twinx()
    sns.histplot(latency_df, x="latency", hue="condition", ax=ax1, palette=[LATENCY_COLOR_1, LATENCY_COLOR_2])
    axes[1].legend()

    legend = ax1.legend()
    legend.remove()

    ax1.set_ylim(0, ymax)
    axes[1].set_yticks([])
    axes[1].set_ylabel("")

    _maybe_save(fig, save_basepath=save_basepath, figure_profile=figure_profile)
    return fig


def plot_joint_erps(
    long_list: List[mne.Evoked],
    short_list: List[mne.Evoked],
    fast_list: List[mne.Evoked],
    slow_list: List[mne.Evoked],
    times: List[float] = (-2.0, -0.8, -0.5, 0.0),
    *,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> Tuple[plt.Figure, plt.Figure, plt.Figure, plt.Figure]:
    """
    Plot joint plots for individual conditions (long, short, fast, slow)
    """

    long = mne.combine_evoked(long_list, weights="equal")
    short = mne.combine_evoked(short_list, weights="equal")
    fast = mne.combine_evoked(fast_list, weights="equal")
    slow = mne.combine_evoked(slow_list, weights="equal")

    long_fig = long.plot_joint(times, title="Long responses", show=False)
    short_fig = short.plot_joint(times, title="Short responses", show=False)
    fast_fig = fast.plot_joint(times, title="Fast responses", show=False)
    slow_fig = slow.plot_joint(times, title="Slow responses", show=False)

    if save_basepath is not None:
        base = Path(save_basepath)
        save_figure(long_fig, base.with_name(base.name + "_long"), profile_name=figure_profile)
        save_figure(short_fig, base.with_name(base.name + "_short"), profile_name=figure_profile)
        save_figure(fast_fig, base.with_name(base.name + "_fast"), profile_name=figure_profile)
        save_figure(slow_fig, base.with_name(base.name + "_slow"), profile_name=figure_profile)

    return long_fig, short_fig, fast_fig, slow_fig


def snapped_topomap_times_ms(
    *,
    evoked: mne.Evoked,
    tmin_s: float,
    tmax_s: float,
    step_ms: float,
) -> np.ndarray:
    _, labels_ms = _make_step_times_s_and_labels_ms(
        evoked,
        tmin_s=tmin_s,
        tmax_s=tmax_s,
        step_ms=step_ms,
    )
    return labels_ms


def plot_joint_condition_evokeds(
    *,
    first_list: List[mne.Evoked],
    second_list: List[mne.Evoked],
    first_label: str,
    second_label: str,
    panel_labels: tuple[str, str] = ("A", "B"),
    time_ms: np.ndarray,
    title: str | None = None,
    figure_profile: str = "jneuro_2col",
    save_basepath: str | Path | None = None,
) -> plt.Figure:
    first = mne.combine_evoked(first_list, weights="equal")
    second = mne.combine_evoked(second_list, weights="equal")
    times_s = (np.asarray(time_ms, dtype=float) / 1e3).tolist()

    n_maps = len(times_s)
    fig_w = max(12.0, 1.35 * n_maps + 2.0)
    fig_h = 8.6
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = GridSpec(2, 1, figure=fig, hspace=0.44)

    def _row_axes(spec) -> tuple[plt.Axes, list[plt.Axes]]:
        inner = spec.subgridspec(
            2,
            n_maps + 1,
            height_ratios=[1.0, 1.6],
            width_ratios=[1.0] * n_maps + [0.08],
            hspace=0.08,
            wspace=0.08,
        )
        topo_axes = [fig.add_subplot(inner[0, idx]) for idx in range(n_maps)]
        cbar_ax = fig.add_subplot(inner[0, -1])
        ts_ax = fig.add_subplot(inner[1, :])
        return ts_ax, topo_axes + [cbar_ax]

    first_ts_ax, first_topo_axes = _row_axes(outer[0])
    second_ts_ax, second_topo_axes = _row_axes(outer[1])

    first.plot_joint(
        times=times_s,
        title=None,
        show=False,
        ts_args={"axes": first_ts_ax, "time_unit": "ms", "spatial_colors": True},
        topomap_args={"axes": first_topo_axes, "time_unit": "ms"},
    )
    second.plot_joint(
        times=times_s,
        title=None,
        show=False,
        ts_args={"axes": second_ts_ax, "time_unit": "ms", "spatial_colors": True},
        topomap_args={"axes": second_topo_axes, "time_unit": "ms"},
    )

    _remove_joint_nave_annotation(fig)
    _thicken_joint_timeseries(first_ts_ax)
    _thicken_joint_timeseries(second_ts_ax)

    _row_label(first_ts_ax, panel_label=panel_labels[0], condition_label=first_label)
    _row_label(second_ts_ax, panel_label=panel_labels[1], condition_label=second_label)
    if title:
        fig.suptitle(title)
    _maybe_save(fig, save_basepath=save_basepath, figure_profile=figure_profile)
    return fig


def _maybe_save(
    fig: plt.Figure,
    save_basepath: str | Path | None,
    figure_profile: str,
) -> None:
    """
    Save the figure if a save path is provided.

    Parameters
    ----------
    fig : plt.Figure
        Figure object.
    save_basepath : str | Path | None
        Base path (no extension). If None, do not save.
    figure_profile : str
        Figure sizing/export profile name.

    Usage example
    -------------
        _maybe_save(fig, "out/figures/erp_topos", "jneuro_1col")
    """
    if save_basepath is None:
        return
    save_figure(fig, save_basepath=save_basepath, profile_name=figure_profile)


def _row_label(ax: plt.Axes, *, panel_label: str, condition_label: str) -> None:
    ax.text(
        -0.28,
        1.18,
        f"({panel_label}) {condition_label}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=TITLE_FONT_SIZE,
        fontweight="bold",
    )


def _thicken_joint_timeseries(ax: plt.Axes, min_linewidth: float = 1.5) -> None:
    for line in ax.lines:
        line.set_linewidth(max(line.get_linewidth(), min_linewidth))


def _remove_joint_nave_annotation(fig: plt.Figure) -> None:
    for text in list(fig.texts):
        if _is_joint_nave_text(text.get_text()):
            text.remove()
    for ax in fig.axes:
        for text in list(ax.texts):
            if _is_joint_nave_text(text.get_text()):
                text.remove()


def _is_joint_nave_text(text: str) -> bool:
    compact = "".join(text.split())
    return compact.startswith(r"N$_{\mathrm{ave}}$=") or compact.startswith(r"N$_{\mathrm{ave}}$$\approx$")


def _place_sequence_panel_label(fig: plt.Figure, ax: plt.Axes, text: str) -> None:
    bbox = ax.get_position()
    x = max(0.005, bbox.x0 - 0.085)
    y = min(0.99, bbox.y1 + 0.02)
    fig.text(
        x,
        y,
        text,
        ha="left",
        va="bottom",
        fontsize=TITLE_FONT_SIZE,
        fontweight="bold",
    )


def _compact_colorbar_axis(fig: plt.Figure, slot_ax: plt.Axes) -> plt.Axes:
    bbox = slot_ax.get_position()
    slot_ax.remove()
    width = bbox.width / 5.0
    height = bbox.height / 2.0
    x0 = bbox.x0 + (bbox.width - width) / 2.0
    y0 = bbox.y0 + (bbox.height - height) / 2.0
    return fig.add_axes([x0, y0, width, height])


def _clip_time_range_to_evoked(
    evoked: mne.Evoked,
    *,
    tmin_s: float,
    tmax_s: float,
) -> tuple[float, float]:
    t0 = float(evoked.times[0])
    t1 = float(evoked.times[-1])

    # clip to available range
    tmin_s = max(float(tmin_s), t0)
    tmax_s = min(float(tmax_s), t1)

    # snap to nearest sample (avoids "0.0" when last sample is -0.00195)
    sfreq = float(evoked.info["sfreq"])
    i_min = int(np.round((tmin_s - t0) * sfreq))
    i_max = int(np.round((tmax_s - t0) * sfreq))

    i_min = max(0, min(i_min, len(evoked.times) - 1))
    i_max = max(0, min(i_max, len(evoked.times) - 1))

    tmin_s_snapped = float(evoked.times[i_min])
    tmax_s_snapped = float(evoked.times[i_max])
    return tmin_s_snapped, tmax_s_snapped
