"""Plots for spectral noise analysis and denoising comparisons."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from schemas.contracts import GPHyperparameterConvergenceResult
from visualization.common import (
    finalize_plot,
    finish_fig,
    prepare_canvas,
    save_figure,
    setup_subplot_grid,
)

AVAILABLE_NOISE_PLOTS: tuple[str, ...] = (
    "noise_vs_time",
    "snr_by_region",
    "noise_heatmap",
    "example_spectrum",
)


def _analysed_rows(df_meta: pd.DataFrame) -> pd.DataFrame:
    """Return the rows that carry noise analysis results."""
    required = {
        "noise_analysis_index",
        "gp_noise_sigma",
        "gp_snr",
        "tool",
        "time",
        "die",
        "region",
        "measurement_id",
        "spectrum_index",
    }
    missing = required - set(df_meta.columns)
    if missing:
        raise ValueError(
            f"df_meta is missing noise analysis columns {sorted(missing)}; run perform_spectral_noise_analysis first."
        )
    df = df_meta[df_meta["noise_analysis_index"].notna()]
    if df.empty:
        raise ValueError("df_meta contains no spectra with noise analysis results.")
    return df


def _plot_noise_vs_time(df: pd.DataFrame, metric: str) -> Figure:
    """Scatter the GP noise (or SNR) against measurement time per tool."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for tool, df_tool in df.groupby("tool"):
        ax.scatter(pd.to_datetime(df_tool["time"]), df_tool[metric], s=14, alpha=0.6, label=str(tool))
    ax.set_xlabel("Measurement time")
    ax.set_ylabel("GP noise sigma" if metric == "gp_noise_sigma" else "GP SNR")
    ax.set_title(f"{ax.get_ylabel()} vs. time")
    ax.legend(title="Tool")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _plot_snr_by_region(df: pd.DataFrame) -> Figure:
    """Draw SNR box plots per region, grouped by tool."""
    regions = sorted(df["region"].unique())
    tools = sorted(df["tool"].unique())
    width = 0.8 / len(tools)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(regions)), 5))
    for tool_pos, tool in enumerate(tools):
        data = [df.loc[(df["region"] == r) & (df["tool"] == tool), "gp_snr"].to_numpy() for r in regions]
        positions = np.arange(len(regions)) + (tool_pos - (len(tools) - 1) / 2) * width
        box = ax.boxplot(data, positions=positions, widths=width * 0.9, patch_artist=True)
        color = f"C{tool_pos}"
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.plot([], [], color=color, linewidth=8, alpha=0.6, label=str(tool))
    ax.set_xticks(np.arange(len(regions)))
    ax.set_xticklabels(regions)
    ax.set_ylabel("GP SNR")
    ax.set_title("SNR by region and tool")
    ax.legend(title="Tool")
    fig.tight_layout()
    return fig


def _plot_noise_heatmap(df: pd.DataFrame) -> Figure:
    """Draw die x region heatmaps of the mean GP noise, one panel per tool."""
    tools = sorted(df["tool"].unique())
    fig, axes = plt.subplots(1, len(tools), figsize=(5 * len(tools), 4.5), squeeze=False)
    vmax = float(df["gp_noise_sigma"].max())
    image = None
    for ax, tool in zip(axes[0], tools, strict=True):
        pivot = df[df["tool"] == tool].pivot_table(
            index="die", columns="region", values="gp_noise_sigma", aggfunc="mean"
        )
        image = ax.imshow(pivot.to_numpy(), aspect="auto", vmin=0.0, vmax=vmax, cmap="viridis")
        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns, rotation=45)
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Region")
        ax.set_ylabel("Die")
        ax.set_title(f"Tool {tool}: mean GP noise sigma")
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="GP noise sigma")
    return fig


def _plot_example_spectrum(
    data: tuple[Any, ...],
    example: dict[str, Any],
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> Figure:
    """Plot one spectrum with its GP mean and confidence band."""
    ary_intensity, ary_energy, df, ary_signal, ary_noise = data
    row = df
    if example.get("measurement_id") is None and "split" in row.columns:
        row = row[row["split"].isin(("train", "val", "test"))]
    for key in ("measurement_id", "die", "region"):
        if example.get(key) is not None:
            row = row[row[key] == example[key]]
    if row.empty:
        raise ValueError(f"No analysed spectrum matches example selection {example}.")
    if example.get("measurement_id") is None and len(row) > 1:
        rng_eff = rng if rng is not None else np.random.default_rng(seed)
        chosen_idx = int(rng_eff.integers(0, len(row)))
        row = row.iloc[chosen_idx]
    else:
        row = row.iloc[0]
    pos, idx = int(row["noise_analysis_index"]), int(row["spectrum_index"])
    n_pts = int(np.sum(np.isfinite(ary_energy[idx])))
    energy = ary_energy[idx, :n_pts]
    mean = ary_signal[pos, :n_pts]
    half = ary_noise[pos, :n_pts]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        energy,
        ary_intensity[idx, :n_pts],
        ".",
        color="gray",
        markersize=4,
        label="Measured",
    )
    ax.plot(energy, mean, color="C3", label="GP mean")
    ax.fill_between(energy, mean - half, mean + half, color="C3", alpha=0.25, label="GP confidence band")
    ax.set_xlabel("Binding energy (eV)")
    ax.set_ylabel("Intensity")
    ax.set_title(
        f"{row['measurement_id']} die {row['die']} {row['region']}: "
        f"noise={row['gp_noise_sigma']:.3g}, SNR={row['gp_snr']:.3g}"
    )
    ax.legend()
    fig.tight_layout()
    return fig


def plot_spectral_noise_analysis(
    data: tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray],
    config: dict[str, Any] | None = None,
) -> dict[str, Figure]:
    """Plot how GP noise and SNR vary over time, tool, die and region.

    Parameters
    ----------
    data : tuple
        ``(ary_intensity, ary_energy, df_meta, ary_spec_analysis_signal,
        ary_spec_analysis_noise)`` where ``df_meta`` carries the columns added
        by ``perform_spectral_noise_analysis``.
    config : dict[str, Any] | None
        ``plots``: names to draw, subset of ``AVAILABLE_NOISE_PLOTS``
        (default all four); ``time_metric``: ``gp_noise_sigma`` (default) or
        ``gp_snr`` for the time plot; ``example``: dict with optional
        ``measurement_id``, ``die``, ``region`` for the example spectrum
        (default first analysed spectrum); ``seed``: optional RNG seed for
        reproducible example selection; ``rng``: optional NumPy Generator;
        ``save_dir``: directory where
        ``<plot>.png`` files are written (default None, not saved).

    Returns
    -------
    dict[str, Figure]
        The created figures keyed by plot name.
    """
    cfg = {
        "plots": list(AVAILABLE_NOISE_PLOTS),
        "time_metric": "gp_noise_sigma",
        "example": {},
        "seed": None,
        "rng": None,
        "save_dir": None,
        **(config or {}),
    }
    unknown = [p for p in cfg["plots"] if p not in AVAILABLE_NOISE_PLOTS]
    if unknown:
        raise ValueError(f"Unknown plots {unknown}; available: {AVAILABLE_NOISE_PLOTS}.")
    if cfg["time_metric"] not in ("gp_noise_sigma", "gp_snr"):
        raise ValueError(f"time_metric must be gp_noise_sigma or gp_snr, got {cfg['time_metric']!r}.")
    raw_seed = cfg["seed"]
    seed_eff = int(raw_seed) if raw_seed is not None and not isinstance(raw_seed, bool) else None
    df = _analysed_rows(data[2])
    data = (data[0], data[1], df, data[3], data[4])
    builders = {
        "noise_vs_time": lambda: _plot_noise_vs_time(df, cfg["time_metric"]),
        "snr_by_region": lambda: _plot_snr_by_region(df),
        "noise_heatmap": lambda: _plot_noise_heatmap(df),
        "example_spectrum": lambda: _plot_example_spectrum(data, cfg["example"], seed=seed_eff, rng=cfg["rng"]),
    }
    figures = {name: builders[name]() for name in cfg["plots"]}
    if cfg["save_dir"] is not None:
        save_dir = Path(str(cfg["save_dir"]))
        for name, fig in figures.items():
            save_figure(
                fig,
                {"save_path": str(save_dir / f"{name}.png")},
                default_dpi=150,
            )
    return figures


def _render_convergence_metric_panel(
    ax: plt.Axes,
    iters: np.ndarray,
    history_data: dict[str, dict[str, list[float]]],
    colors: dict[str, Any],
    metric_key: str,
    title: str,
    ylabel: str,
) -> None:
    """Plot a single GP hyperparameter convergence metric across regions."""
    for reg, hist in history_data.items():
        ax.plot(iters, hist[metric_key], label=reg, color=colors[reg], lw=2)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Adam Iterations")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")


def _render_relative_sigma_error_panel(
    ax: plt.Axes,
    iters: np.ndarray,
    history_data: dict[str, dict[str, list[float]]],
    colors: dict[str, Any],
    num_iterations: int,
) -> None:
    """Plot percentage deviation of noise sigma relative to final iteration."""
    for reg, hist in history_data.items():
        final_s = hist["noise_sigma"][-1]
        denom = final_s if abs(final_s) > 1e-12 else 1.0
        rel_err = np.array([abs(s - final_s) / denom * 100.0 for s in hist["noise_sigma"]])
        ax.plot(iters, rel_err, label=reg, color=colors[reg], lw=2)
    ax.axhline(5.0, color="gray", linestyle="--", label="5% Error Threshold")
    ax.axhline(1.0, color="black", linestyle=":", label="1% Error Threshold")
    ax.set_title(
        f"(d) Relative Error of Noise Sigma vs Iteration {num_iterations} (%)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Adam Iterations")
    ax.set_ylabel("Relative Error (%)")
    ax.set_ylim(-1, 50)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")


_CONVERGENCE_METRIC_KEYS: tuple[str, ...] = (
    "loss",
    "noise_sigma",
    "lengthscale",
)


def _validate_convergence_result(
    data: GPHyperparameterConvergenceResult,
) -> None:
    """Validate regions, trace keys, and metric lengths on convergence data."""
    if not data.regions or not data.traces:
        raise ValueError("GPHyperparameterConvergenceResult requires non-empty regions and traces.")
    if data.num_iterations < 1:
        raise ValueError(f"GPHyperparameterConvergenceResult.num_iterations must be >= 1, got {data.num_iterations}.")
    region_set = set(data.regions)
    trace_set = set(data.traces)
    if region_set != trace_set:
        raise ValueError(
            "GPHyperparameterConvergenceResult regions and traces keys must "
            f"match: regions={sorted(region_set)}, traces={sorted(trace_set)}."
        )
    for reg in data.regions:
        hist = data.traces[reg]
        for key in _CONVERGENCE_METRIC_KEYS:
            if key not in hist:
                raise ValueError(f"Trace for region '{reg}' is missing required metric '{key}'.")
            if len(hist[key]) != data.num_iterations:
                raise ValueError(
                    f"Trace '{key}' for region '{reg}' has length {len(hist[key])}, expected {data.num_iterations}."
                )


def plot_gp_hyperparameter_convergence(
    data: GPHyperparameterConvergenceResult,
    plot_config: dict[str, Any] | None = None,
) -> Figure:
    """Plot precomputed optimization convergence of GP hyperparameters.

    Generates a 4-panel figure showing:
      (a) Negative Marginal Log-Likelihood (-MLL)
      (b) Learned Noise Sigma (physical intensity units)
      (c) Learned Kernel Lengthscale (eV)
      (d) Relative Error of Noise Sigma vs. Final Iteration (%)
    """
    if not isinstance(data, GPHyperparameterConvergenceResult):
        raise TypeError(
            "plot_gp_hyperparameter_convergence requires a "
            "GPHyperparameterConvergenceResult, "
            f"got {type(data).__name__}."
        )
    _validate_convergence_result(data)

    cfg = plot_config or {}
    history_data = data.traces
    num_iterations = data.num_iterations
    regions = list(data.regions)

    # Render the three metric curves plus relative sigma error panel.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    iters = np.arange(1, num_iterations + 1)
    cmap = plt.get_cmap("tab10")
    colors = {reg: cmap(i % 10) for i, reg in enumerate(regions)}
    panels = (
        (axes[0, 0], "loss", "(a) Negative Marginal Log-Likelihood (-MLL)", "Loss (-MLL)"),
        (
            axes[0, 1],
            "noise_sigma",
            "(b) Learned Noise Sigma (Physical Intensity Units)",
            "Noise Sigma (counts)",
        ),
        (
            axes[1, 0],
            "lengthscale",
            "(c) Learned Kernel Lengthscale (eV)",
            "Lengthscale (eV)",
        ),
    )
    for ax, metric_key, title, ylabel in panels:
        _render_convergence_metric_panel(ax, iters, history_data, colors, metric_key, title, ylabel)
    _render_relative_sigma_error_panel(axes[1, 1], iters, history_data, colors, num_iterations)
    fig.tight_layout()
    save_figure(fig, cfg, default_dpi=300)
    if bool(cfg.get("show", False)):
        plt.show()
    return fig


def _select_denoise_comparison_rows(df_meta: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, str, int]:
    """Select metadata rows for one session and die in denoise comparison."""
    if df_meta.empty:
        raise ValueError("df_meta is empty.")
    die = int(cfg.get("die", 0))
    subset_die = df_meta[df_meta["die"] == die]
    if subset_die.empty:
        raise ValueError(f"No spectra found in df_meta for die={die}.")
    meas_id = cfg.get("measurement_id")
    if meas_id is None and "split" in subset_die.columns:
        train_rows = subset_die[subset_die["split"] == "train"]
        if not train_rows.empty:
            meas_id = str(train_rows["measurement_id"].iloc[0])
    if meas_id is None:
        meas_id = str(subset_die["measurement_id"].iloc[0])
    session_rows = subset_die[subset_die["measurement_id"] == str(meas_id)]
    if session_rows.empty:
        raise ValueError(f"No spectra found for measurement_id={meas_id!r}, die={die}.")
    return session_rows, str(meas_id), die


def plot_denoise_spectrum_comparison(
    intensity_pair: tuple[np.ndarray, np.ndarray],
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[Figure, Any]:
    """Plot non-denoised vs. denoised spectra across all regions for a session.

    Renders non-denoised spectra in solid black and denoised spectra in dashed
    dark pink across all regions of a selected measurement session (defaulting
    to the first available training measurement).

    Parameters
    ----------
    intensity_pair : tuple[np.ndarray, np.ndarray]
        Tuple of (ary_intensity_non_denoised, ary_intensity_denoised).
    ary_energy : np.ndarray
        2D array of binding energies in eV of shape (N_total, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'spectrum_index', 'measurement_id',
        'die', and 'region'.
    plot_config : dict[str, Any] | None, optional
        Dictionary of plotting options:
        - 'measurement_id' (str | None): Session to plot (defaults to first
          available 'train' session).
        - 'die' (int): Die index to plot (default 0).
        - 'invert_x' (bool): Invert energy axis per XPS convention (default
          True).
        - 'save_path' (str | None): Optional file path to save the figure.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[Figure, Any]
        Tuple of (Figure, Axes array).
    """
    if not (isinstance(intensity_pair, tuple) and len(intensity_pair) == 2):
        raise ValueError("intensity_pair must be a 2-tuple of (ary_intensity_non_denoised, ary_intensity_denoised).")
    ary_non_denoised, ary_denoised = intensity_pair
    cfg = plot_config or {}
    session_rows, meas_id, die = _select_denoise_comparison_rows(df_meta, cfg)
    regions = list(session_rows["region"].unique())
    fig, axes, axes_flat = setup_subplot_grid(len(regions), max_cols=3, col_w=5.0, row_h=3.8)

    # Plot non-denoised (solid black) vs denoised (dashed pink) per region.
    for idx, region_name in enumerate(regions):
        ax = axes_flat[idx]
        spec_idx = int(session_rows[session_rows["region"] == region_name].iloc[0]["spectrum_index"])
        n_pts = int(np.sum(np.isfinite(ary_energy[spec_idx])))
        energy_grid = ary_energy[spec_idx, :n_pts]
        ax.plot(
            energy_grid,
            ary_non_denoised[spec_idx, :n_pts],
            color="black",
            linestyle="-",
            linewidth=1.5,
            label="Non-denoised",
        )
        ax.plot(
            energy_grid,
            ary_denoised[spec_idx, :n_pts],
            color="#C71585",
            linestyle="--",
            linewidth=1.7,
            label="Denoised",
        )
        ax.legend(loc="best", fontsize="x-small")
        finalize_plot(
            ax,
            title=f"Region: {region_name}",
            xlabel="Binding Energy (eV)",
            ylabel="Intensity (counts / a.u.)",
            invert_x=bool(cfg.get("invert_x", True)),
            grid_alpha=0.5,
        )

    fig.suptitle(
        f"Non-Denoised vs. Denoised Spectra | {meas_id} (Die {die})",
        fontsize=13,
        fontweight="bold",
    )
    finish_fig(fig, cfg)
    return fig, axes


def plot_denoise_atomic_percentage_mae(
    df_denoise_atomic_samples: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[Figure, plt.Axes]:
    """Plot box plot of atomic percentage MAE (Denoised vs. Non-Denoised).

    Draws regional box plots of ``abs_diff_atomic_percentage`` across all
    evaluated dies and sessions, with mean and standard deviation annotated for
    each region.

    Parameters
    ----------
    df_denoise_atomic_samples : pd.DataFrame
        Sample-level DataFrame returned by
        ``compare_denoised_atomic_percentages`` containing 'region' and
        'abs_diff_atomic_percentage'.
    plot_config : dict[str, Any] | None, optional
        Dictionary of plotting options:
        - 'figsize' (tuple[float, float]): Figure size (default (9, 5.5)).
        - 'title' (str | None): Custom plot title.
        - 'save_path' (str | None): Optional file path to save the figure.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[Figure, plt.Axes]
        Tuple of (Figure, Axes).
    """
    if df_denoise_atomic_samples.empty:
        raise ValueError("df_denoise_atomic_samples is empty.")
    required_cols = {"region", "abs_diff_atomic_percentage"}
    missing = required_cols - set(df_denoise_atomic_samples.columns)
    if missing:
        raise KeyError(f"df_denoise_atomic_samples missing required columns: {sorted(missing)}.")

    cfg = plot_config or {}
    df = df_denoise_atomic_samples.copy()
    regions = list(df["region"].unique())
    fig, ax = prepare_canvas(cfg.get("ax"), cfg.get("figsize", (9.0, 5.5)), 1, 1)

    sns.boxplot(
        data=df,
        x="region",
        y="abs_diff_atomic_percentage",
        order=regions,
        ax=ax,
        color="#8ecae6",
        width=0.5,
        showfliers=False,
        boxprops={"alpha": 0.75, "edgecolor": "#023047"},
    )
    sns.stripplot(
        data=df,
        x="region",
        y="abs_diff_atomic_percentage",
        order=regions,
        ax=ax,
        color="#023047",
        alpha=0.55,
        size=4,
        jitter=0.18,
    )

    max_y = float(df["abs_diff_atomic_percentage"].max())
    # Overlay mean ± std error bars and numeric MAE annotations per region.
    for idx, region_name in enumerate(regions):
        vals = df.loc[df["region"] == region_name, "abs_diff_atomic_percentage"].to_numpy(dtype=float)
        if vals.size == 0:
            continue
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        top_pos = max(float(np.max(vals)), mean_val + std_val)
        max_y = max(max_y, top_pos)

        ax.errorbar(
            idx,
            mean_val,
            yerr=[[min(mean_val, std_val)], [std_val]],
            fmt="o",
            color="#d81b60",
            ecolor="#d81b60",
            elinewidth=1.8,
            capsize=4.5,
            markersize=6,
            zorder=5,
            label="Mean ± Std (MAE)" if idx == 0 else None,
        )
        ax.text(
            idx,
            top_pos + max(0.02 * max_y, 0.005),
            f"{mean_val:.3f}%\n±{std_val:.3f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#023047",
            zorder=6,
        )

    ax.set_ylim(0.0, max_y * 1.28 + 0.02)
    ax.legend(loc="upper right", fontsize=9)
    plot_title = cfg.get(
        "title",
        "Atomic % MAE by Region (Denoised vs. Non-Denoised Spectra)",
    )
    finalize_plot(
        ax,
        title=plot_title,
        xlabel="Region",
        ylabel="Absolute Error |Denoised - Non-Denoised| (at. %)",
        invert_x=False,
        grid_alpha=0.5,
    )
    finish_fig(fig, cfg)
    return fig, ax
