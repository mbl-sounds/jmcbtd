# %%
from __future__ import annotations
import os
import shutil
import pickle
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# import h5py
from matplotlib import gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke, SimplePatchShadow, Normal
import utils
import matplotlib.pyplot as plt
import numpy as np
import torch as th
import torch.nn.functional as F
import polars as pl

plt.rcParams.update({"font.family": "serif", "font.size": 9})
is_thesis = True


# %%
def _safe_get(d: Dict[str, Any], key: str, default=None):
    try:
        return d.get(key, default)
    except Exception:
        return default


def _coerce_error_list(x) -> Optional[List[float]]:
    """Return x as a list[float] if possible; otherwise None."""
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        try:
            return [float(v) for v in x]
        except Exception:
            return None
    return None


def _extract_identifiers(data: Dict[str, Any]) -> Tuple[Any, Any, Any, Optional[int]]:
    c_ratio = _safe_get(data, "c_ratio")
    core_rank = _safe_get(data, "core_rank")
    nr_src = _safe_get(data, "nr_src")
    sigma = _safe_get(data, "sigma")
    affinity_threshold = _safe_get(data, "affinity_threshold")
    num_dim = None
    try:
        n_s = data.get("n_s", None)
        num_dim = len(n_s) if n_s is not None else None
    except Exception:
        num_dim = None
    return c_ratio, core_rank, nr_src, num_dim, sigma, affinity_threshold


def _rows_from_pickle_dict(
    data: Dict[str, Any],
    algorithm: str,
    file_path: Path,
) -> Iterable[Dict[str, Any]]:
    """
    Normalize a single pickle dict into rows.

    Rules:
      - If 'errors' with 'ind'/'cl' (lists-of-lists) exists:
          * add up to two rows:
            - joint=False for 'ind' using last inner list
            - joint=True  for 'cl'  using last inner list
        (ignore 'common_left' in this case)
      - Else, if 'reconstruction_error' exists:
          * one row with joint = bool(data.get('common_left', False))
    """
    c_ratio, core_rank, nr_src, num_dim, sigma, affinity_threshold = _extract_identifiers(
        data
    )

    errs = _safe_get(data, "errors") or {}
    has_nested = isinstance(errs, dict) and (("ind" in errs) or ("cl" in errs))

    # compute tail EDC shape error if possible
    if algorithm == "jmcbtd":
        reconstructed_rirs = data.get("reconstructed_rirs_cl")
    elif algorithm == "sbtd":
        reconstructed_rirs = data.get("reconstructed_rirs")
    elif algorithm == "glram":
        reconstructed_rirs = data.get("rirs_reconstructed")
    true_rirs = data.get("rirs_true", [])

    tail_edc_error = []
    # this is a hack because I am dumb and didn't save the sampling rate in the data for
    # all experiments
    match data["config"]["experiment_name"]:
        case "joint_compression_compact_array_center":
            tail_ms = 14.0
            fs = 48000
        case "joint_compression_smard_2X0X":
            tail_ms = 13.0
            fs = 48000
        case "joint_compression_sriracha_C1":
            tail_ms = 9.0
            fs = 36000
        case "joint_compression_churchir_HO":
            tail_ms = 171.0
            fs = 36000

    for h_true, h_hat in zip(true_rirs, reconstructed_rirs):
        tail_edc_error_, info = tail_log_envelope_mae_db(
            h_true=h_true, h_hat=h_hat, fs=fs, tail_ms=tail_ms
        )
        tail_edc_error.append(tail_edc_error_)

    if has_nested:
        for kind, joint_flag in (("ind", False), ("cl", True)):
            c_ratio_cl = _safe_get(data, "c_ratio_cl", None)
            series_ll = errs.get(kind, None)
            last_series = None
            if isinstance(series_ll, (list, tuple)) and len(series_ll) > 0:
                candidate = series_ll[-1]
                last_series = _coerce_error_list(candidate)

            if last_series is not None:
                yield {
                    "algorithm": algorithm,
                    "file": file_path.name,
                    "c_ratio": c_ratio if not joint_flag else c_ratio_cl,
                    "core_rank": max(core_rank),
                    "blocks": _safe_get(data, "blocks", None),
                    "nr_src": nr_src,
                    "num_dim": num_dim,
                    "joint": joint_flag,
                    "error_series": last_series,
                    "tail_edc_error_series": tail_edc_error,
                    "sigma": sigma,
                    "affinity_threshold": affinity_threshold,
                    "mc_run": _safe_get(data, "mc_run", 0),
                }
        return  # done

    # Fallback: flat reconstruction_error + optional common_left
    recon = _coerce_error_list(_safe_get(data, "reconstruction_error"))
    if recon is not None:
        joint_flag = bool(_safe_get(data, "common_left", True))
        yield {
            "algorithm": algorithm,
            "file": file_path.name,
            "c_ratio": c_ratio,
            "core_rank": max(core_rank),
            "blocks": _safe_get(data, "blocks", None),
            "nr_src": nr_src,
            "num_dim": num_dim,
            "joint": joint_flag,
            "error_series": recon,
            "tail_edc_error_series": tail_edc_error,
            "sigma": sigma,
            "affinity_threshold": affinity_threshold,
            "mc_run": _safe_get(data, "mc_run", 0),
        }


def estimate_direct_onset(h: th.Tensor, rel_db: float = -20.0) -> int:
    """
    Estimate direct-path onset as the first sample whose magnitude exceeds
    rel_db below the peak magnitude.
    """
    if h.ndim != 1:
        raise ValueError("h must be a 1D tensor")

    abs_h = th.abs(h)
    peak = abs_h.max()
    if peak <= 0:
        return 0

    threshold = peak * (10.0 ** (rel_db / 20.0))
    idx = th.nonzero(abs_h >= threshold, as_tuple=False)
    return int(idx[0].item()) if idx.numel() > 0 else 0


def schroeder_edc_db(h: th.Tensor, eps: float = 1e-12) -> th.Tensor:
    """
    Schroeder energy decay curve in dB, normalized to 0 dB at n=0.
    """
    if h.ndim != 1:
        raise ValueError("h must be a 1D tensor")

    energy = h**2
    edc = th.flip(th.cumsum(th.flip(energy, dims=[0]), dim=0), dims=[0])
    edc = edc / (edc[0] + eps)
    return 10.0 * th.log10(edc + eps)


def tail_edc_shape_mae_db(
    h_true: th.Tensor,
    h_hat: th.Tensor,
    fs: float,
    tail_start: int = None,
    direct_onset: int = None,
    tail_ms: float = 50.0,
    onset_rel_db: float = -20.0,
    floor_db: float = -40.0,
    eps: float = 1e-12,
):
    """
    Compare the decay shape of the tail using normalized Schroeder EDCs.

    Steps:
      1) compute EDCs of true and reconstructed RIR
      2) define tail start
      3) renormalize both EDCs to 0 dB at tail_start
      4) compute mean absolute difference over the tail

    Parameters
    ----------
    h_true, h_hat : th.Tensor
        1D tensors of equal length [T].
    fs : float
        Sampling rate in Hz.
    tail_start : int, optional
        Explicit sample where tail starts.
    direct_onset : int, optional
        Direct-path onset; if None, estimated from h_true.
    tail_ms : float
        Tail begins this many ms after direct onset.
    onset_rel_db : float
        Threshold for direct-onset estimation.
    floor_db : float
        Ignore/clip values below this dB floor to avoid unstable very-late region.
    eps : float
        Numerical stability constant.

    Returns
    -------
    metric_db : float
        Mean absolute tail EDC difference in dB (lower is better).
    info : dict
        Includes direct_onset and tail_start.
    """
    if h_true.ndim != 1 or h_hat.ndim != 1:
        raise ValueError("h_true and h_hat must be 1D tensors")
    if h_true.shape != h_hat.shape:
        raise ValueError("h_true and h_hat must have the same shape")

    T = h_true.numel()

    if tail_start is None:
        if direct_onset is None:
            direct_onset = estimate_direct_onset(h_true, rel_db=onset_rel_db)
        tail_offset = int(round(tail_ms * fs / 1000.0))
        tail_start = min(direct_onset + tail_offset, T - 1)
    else:
        tail_start = int(max(0, min(tail_start, T - 1)))

    edc_true_db = schroeder_edc_db(h_true, eps=eps)
    edc_hat_db = schroeder_edc_db(h_hat, eps=eps)

    # Normalize both curves to 0 dB at tail start -> compare decay shape only
    edc_true_tail = edc_true_db[tail_start:] - edc_true_db[tail_start]
    edc_hat_tail = edc_hat_db[tail_start:] - edc_hat_db[tail_start]

    mask = (edc_true_tail <= 0.0) & (edc_true_tail >= floor_db)

    if not th.any(mask):
        return float("nan"), {
            "direct_onset": direct_onset,
            "tail_start": tail_start,
            "n_samples": 0,
        }

    metric_db = th.mean(th.abs(edc_true_tail[mask] - edc_hat_tail[mask]))

    return float(metric_db.item()), {
        "direct_onset": direct_onset,
        "tail_start": tail_start,
        "n_samples": int(mask.sum().item()),
    }


def smoothed_energy_envelope(
    h: th.Tensor,
    win_len: int,
    eps: float = 1e-12,
) -> th.Tensor:
    """
    Compute a smoothed local-energy envelope:
        env[n] = moving_average(h[n]^2)

    Parameters
    ----------
    h : th.Tensor
        1D tensor of shape [T].
    win_len : int
        Window length in samples.
    eps : float
        Numerical stability constant.

    Returns
    -------
    th.Tensor
        Smoothed energy envelope, shape [T].
    """
    if h.ndim != 1:
        raise ValueError("h must be a 1D tensor")
    if win_len < 1:
        raise ValueError("win_len must be >= 1")

    # [1, 1, T]
    x = (h**2).reshape(1, 1, -1)

    # simple moving-average filter
    kernel = th.ones(1, 1, win_len, device=h.device, dtype=h.dtype) / win_len

    # same-length output
    pad_left = win_len // 2
    pad_right = win_len - 1 - pad_left
    x_pad = F.pad(x, (pad_left, pad_right), mode="reflect")

    env = F.conv1d(x_pad, kernel).reshape(-1)

    return env + eps


def tail_log_envelope_mae_db(
    h_true: th.Tensor,
    h_hat: th.Tensor,
    fs: float,
    tail_start: int = None,
    direct_onset: int = None,
    tail_ms: float = 50.0,
    onset_rel_db: float = -20.0,
    smooth_ms: float = 10.0,
    floor_db: float = -40.0,
    eps: float = 1e-12,
):
    """
    Tail-specific log-envelope MAE in dB.

    Steps:
      1) compute smoothed local-energy envelopes of h_true and h_hat
      2) convert envelopes to dB
      3) compare them on the tail only
      4) return mean absolute difference in dB

    Parameters
    ----------
    h_true : th.Tensor
        Ground-truth RIR, shape [T].
    h_hat : th.Tensor
        Reconstructed RIR, shape [T].
    fs : float
        Sampling frequency in Hz.
    tail_start : int, optional
        Explicit start sample of the tail.
    direct_onset : int, optional
        Explicit direct-path onset. If None and tail_start is None, estimated from h_true.
    tail_ms : float
        Tail starts tail_ms milliseconds after direct onset.
    onset_rel_db : float
        Relative threshold for automatic onset estimation.
    smooth_ms : float
        Smoothing window length in ms for local-energy envelope.
    floor_db : float
        Optional dB floor to avoid unstable very-small values.
    eps : float
        Numerical stability constant.

    Returns
    -------
    metric_db : float
        Mean absolute log-envelope difference on the tail, in dB (lower is better).
    info : dict
        Contains direct_onset, tail_start, and smoothing window length in samples.
    """
    if h_true.ndim != 1 or h_hat.ndim != 1:
        raise ValueError("h_true and h_hat must both be 1D tensors")
    if h_true.shape != h_hat.shape:
        raise ValueError("h_true and h_hat must have the same shape")

    T = h_true.numel()

    # determine tail start
    if tail_start is None:
        if direct_onset is None:
            direct_onset = estimate_direct_onset(h_true, rel_db=onset_rel_db)
        tail_offset = int(round(tail_ms * fs / 1000.0))
        tail_start = min(direct_onset + tail_offset, T - 1)
    else:
        tail_start = int(max(0, min(tail_start, T - 1)))

    # smoothing window
    win_len = max(1, int(round(smooth_ms * fs / 1000.0)))

    # smoothed local-energy envelopes
    env_true = smoothed_energy_envelope(h_true, win_len=win_len, eps=eps)
    env_hat = smoothed_energy_envelope(h_hat, win_len=win_len, eps=eps)

    # convert to dB
    env_true_db = 10.0 * th.log10(env_true)
    env_hat_db = 10.0 * th.log10(env_hat)

    # tail only
    env_true_tail_db = env_true_db[tail_start:] - env_true_db[tail_start]
    env_hat_tail_db = env_hat_db[tail_start:] - env_hat_db[tail_start]

    mask = (env_true_tail_db <= 0.0) & (env_true_tail_db >= floor_db)

    if not th.any(mask):
        return float("nan"), {
            "direct_onset": direct_onset,
            "tail_start": tail_start,
            "n_samples": 0,
        }

    metric_db = th.mean(th.abs(env_true_tail_db[mask] - env_hat_tail_db[mask]))

    return float(metric_db.item()), {
        "direct_onset": direct_onset,
        "tail_start": tail_start,
        "n_samples": int(mask.sum().item()),
    }


def load_results_to_polars(root_dir: str | Path) -> pl.DataFrame:
    """
    Walks <root>/<algorithm>/*.(pkl|pickle), reads dict pickles, and returns a Polars DataFrame.

    Columns:
        algorithm (str)
        file (str)
        c_ratio (f64)
        core_rank (f64)
        nr_src (f64)
        num_dim (i64)
        joint (bool)               # False: 'ind' / default; True: 'cl' / common-left
        error_series (list[f64])   # full error trajectory
        tail_edc_error_series (list[f64])  # tail EDC error trajectory
        sigma (f64 or None)            # if present in pickle
        affinity_threshold (f64 or None)  # if present in pickle

    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Root directory not found: {root}")

    rows: List[Dict[str, Any]] = []
    exts = {".pkl", ".pickle"}

    for algo_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        algorithm = algo_dir.name

        for pkl_path in algo_dir.rglob("*"):
            if not pkl_path.is_file() or pkl_path.suffix.lower() not in exts:
                continue

            try:
                with pkl_path.open("rb") as f:
                    data = pickle.load(f)
            except Exception as e:
                print(f"[WARN] Failed to read {pkl_path}: {e}")
                continue

            if not isinstance(data, dict):
                continue

            try:
                for row in _rows_from_pickle_dict(data, algorithm, pkl_path):
                    rows.append(row)
            except Exception as e:
                print(f"[WARN] Failed to parse {pkl_path}: {e}")
                continue

    if not rows:
        # Empty DF with intended schema
        return pl.DataFrame(
            schema={
                "algorithm": pl.Utf8,
                "file": pl.Utf8,
                "c_ratio": pl.Float64,
                "core_rank": pl.Int64,
                "blocks": pl.Int64,
                "num_dim": pl.Int64,
                "n_s_len": pl.Int64,
                "joint": pl.Boolean,
                "error_series": pl.List(pl.Float64),
                "tail_edc_error_series": pl.List(pl.Float64),
                "sigma": pl.Float64,
                "affinity_threshold": pl.Float64,
                "mc_run": pl.Int64,
            }
        )

    df = pl.from_dicts(rows)
    # Normalize dtypes
    df = df.with_columns(
        pl.col("c_ratio").cast(pl.Float64, strict=False),
        pl.col("core_rank").cast(pl.Int64, strict=False),
        pl.col("blocks").cast(pl.Int64, strict=False),
        pl.col("nr_src").cast(pl.Float64, strict=False),
        pl.col("num_dim").cast(pl.Int64, strict=False),
        pl.col("joint").cast(pl.Boolean, strict=False),
        pl.col("error_series").cast(pl.List(pl.Float64), strict=False),
        pl.col("tail_edc_error_series").cast(pl.List(pl.Float64), strict=False),
        pl.col("sigma").cast(pl.Float64, strict=False),
        pl.col("affinity_threshold").cast(pl.Float64, strict=False),
        pl.col("mc_run").cast(pl.Int64, strict=False),
    )
    return df


def plot_fitted_polynomial(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    degree: int = 2,
    label: Optional[str] = None,
    xlims: Optional[Tuple[float, float]] = None,
    **plot_kwargs,
):
    """Fit and plot a polynomial of given degree to (x, y) data."""
    if len(x) < degree + 1:
        print(
            f"[WARN] Not enough data points ({len(x)}) to fit a polynomial of degree {degree}."
        )
        return

    coeffs = np.polyfit(x, y, degree)
    poly = np.poly1d(coeffs)

    l = None
    if xlims is not None:
        x_fit = np.linspace(xlims[0], xlims[1], 100)
        y_fit = poly(x_fit)
        (l,) = ax.plot(x_fit, y_fit, alpha=0.5, label="_", **plot_kwargs)
    x_fit = np.linspace(np.min(x), np.max(x), 100)
    y_fit = poly(x_fit)
    (l,) = ax.plot(x_fit, y_fit, label=label, **plot_kwargs)

    # ax.scatter(x, y, color=l.get_color(), marker=".", alpha=0.5, s=15)


def error_adjusted_for_cr(df: pl.DataFrame) -> pl.DataFrame:
    """
    Residualize error against compression_ratio within each (algorithm, num_dim) group.
    Returns a NEW DataFrame with columns: algorithm, num_dim, core_rank, error_adj.
    Original df is not modified.
    """
    tmp = df.select(
        ["error", "c_ratio", "core_rank", "algorithm", "num_dim"]
    ).drop_nulls()

    pieces = []
    for g in tmp.partition_by(["algorithm", "num_dim"], maintain_order=True):
        alg = g["algorithm"][0]
        d = g["num_dim"][0]

        y = g["error"].to_numpy()
        cr = g["c_ratio"].to_numpy()

        # If CR has no variance, just center error; else remove linear effect of CR
        if np.std(cr) < 1e-12:
            y_hat = np.full_like(y, y.mean())
        else:
            slope, intercept = np.polyfit(cr, y, 1)  # linear fit: error ~ cr
            y_hat = slope * cr + intercept

        resid = y - y_hat  # error adjusted for compression_ratio

        pieces.append(
            pl.DataFrame(
                {
                    "algorithm": [alg] * len(resid),
                    "num_dim": [d] * len(resid),
                    "core_rank": g["core_rank"],
                    "error_adj": resid,
                }
            )
        )

    return pl.concat(pieces) if pieces else pl.DataFrame([])


# alg_core_df = df.filter(
#     pl.col("algorithm").is_in(["sbtd", "jmcbtd"]),
# ).group_by(
#     ["algorithm", "num_dim"]
# ).df
# adj = error_adjusted_for_cr(alg_core_df)
# curve = (
#     adj.group_by(["algorithm", "num_dim", "core_rank"])
#        .agg(pl.col("error_adj").mean().alias("error_adj_mean"))
#        .sort(["algorithm", "num_dim", "core_rank"])
# )
# plt.figure()
# for (alg, d), g in curve.group_by(["algorithm", "num_dim"]):
#     plt.plot(g["core_rank"], g["error_adj_mean"], label=f"{alg}, D={d}")
# # plt.title(f"{alg}, num_dim={d} (error adjusted for compression_ratio)")
# plt.xlabel("core_rank")
# plt.ylabel("Adjusted error")
# plt.ylim(bottom=-0.5, top=0.5)
# plt.tight_layout()
# plt.legend()
# plt.show()

# %% compact array center
experiment_path = "results/20251023-104858_joint_compression_compact_array_center"
config = json.load(open(os.path.join(experiment_path, "config.json")))
nr_src = 0
exp_name = f"compact_array_{nr_src}"
plot_title = f"Simulated Array{" - " if is_thesis else "\n"}Source {"near" if nr_src==0 else "far"}"
lower_lim = -30
upper_lim = -10
axs_nr_tee = 0
# %% compact array center
experiment_path = "results/20251023-104858_joint_compression_compact_array_center"
config = json.load(open(os.path.join(experiment_path, "config.json")))
nr_src = 1
exp_name = f"compact_array_{nr_src}"
plot_title = f"Simulated Array{" - " if is_thesis else "\n"}Source {"near" if nr_src==0 else "far"}"
lower_lim = -20
upper_lim = 0
axs_nr_tee = 1
# %% smard 2X0X
experiment_path = "results/20251113-021813_joint_compression_smard_2X0X"
exp_name = "smard_2X0X"
nr_src = 0
plot_title = f"SMARD 2X0X"
lower_lim = -20
upper_lim = 0
# %% smard 200X
experiment_path = "results/20251110-144153_joint_compression_smard_200X"
exp_name = "smard_200X"
nr_src = 0
plot_title = f"SMARD 200X"
lower_lim = -40
upper_lim = 0
# %% sriracha C1
experiment_path = "results/20251126-143351_joint_compression_sriracha_C1"
exp_name = "sriracha_C1"
nr_src = 0
plot_title = f"SRIRACHA C1"
lower_lim = -20
upper_lim = 0
# %% ChurchIR
experiment_path = "results/20251221-144642_joint_compression_churchir_HO"
exp_name = "churchIR"
nr_src = 0
plot_title = f"ChurchIR"
lower_lim = -30
upper_lim = 0
axs_nr_tee = 2

# %%
colors = {
    "glram": "black",
    "jmcbtd": "tab:blue",
    "sbtd": "tab:orange",
}
linestyles = {
    1: (0, ()),  # solid
    2: (0, (5, 5)),  # dashed
    3: (0, (3, 1, 1, 1)),  # dash-dot
    # 4: (0, (3, 1, 1, 1)),  # dash-dot
    8: (0, (1, 1)),  # dotted
    4: (0, (5, 1)),  # long dash
    12: (0, (1, 5)),  # short dash
}
markers = {
    "jmcbtd": "o",
    "glram": "x",
    "sbtd": "D",
}
names = {
    "jmcbtd": "JMCBTD",
    "glram": "GLRAM",
    "sbtd": "SMCBTD",
}
# %%
data_path = os.path.join(experiment_path, "data")
figure_path = os.path.join(experiment_path, "figures")
os.makedirs(figure_path, exist_ok=True)

# %%
df = (
    load_results_to_polars(data_path)
    .with_columns(
        pl.int_ranges(0, pl.col("error_series").list.len()).alias(
            "mic_ind"
        ),  # list[int] per row
        pl.col("nr_src").fill_null(0),
    )
    .explode(["error_series", "tail_edc_error_series", "mic_ind"])  # align-wise explode
    .rename(
        {"error_series": "error", "tail_edc_error_series": "tail_edc_error"}
    )  # scalar float per row
    .with_columns(
        pl.col("error").cast(pl.Float64), pl.col("tail_edc_error").cast(pl.Float64)
    )
)


# %%
# #####################################################################################
# Plot reconstruction error comparison at D=3 for individual compression vs joint
# compression at different core_ranks
sigmas = [0.4, 0.5, 0.6]
lightness_values = np.linspace(0.8, 0.3, len(sigmas))
greys = plt.get_cmap("Greys")(lightness_values)
oranges = plt.get_cmap("Oranges")(lightness_values)
blues = plt.get_cmap("Blues")(lightness_values)
greens = plt.get_cmap("Greens")(lightness_values)
purples = plt.get_cmap("Purples")(lightness_values)

linestyles = {
    1: (0, ()),  # solid
    2: (0, (5, 5)),  # dashed
    3: (0, (3, 1, 1, 1)),  # dash-dot
    4: (0, (5, 1)),  # long dash
}

BASE = ["algorithm", "core_rank", "num_dim", "c_ratio", "nr_src", "joint"]
agg_hparam_1 = (
    df.filter(
        pl.col("num_dim") == 3,
        pl.col("nr_src").is_in([nr_src]),
        pl.col("algorithm").is_in(["jmcbtd"]),
        pl.col("core_rank").is_in([1, 4]),
        pl.col("sigma").is_in(sigmas),
    )
    .group_by(
        [
            "algorithm",
            "core_rank",
            "blocks",
            "num_dim",
            "c_ratio",
            "nr_src",
            "joint",
            "sigma",
            "affinity_threshold",
        ]
    )
    .agg(pl.mean("error").alias("mean_error"))
)
print(agg_hparam_1)
fig, axs = plt.subplots(
    1,
    1,
    figsize=utils.figureSizeFromPt(400, ratio=0.6),
    sharey=True,
    gridspec_kw={"wspace": 0.1, "width_ratios": [1]},
)
for (algorithm, core_rank, joint, num_dim, nr_src), grp in agg_hparam_1.sort(
    ["joint", "core_rank"]
).group_by(["algorithm", "core_rank", "joint", "num_dim", "nr_src"]):
    grp = grp.sort("c_ratio")
    match (algorithm, core_rank, joint):
        case ("jmcbtd", 1, False):
            color = greys[0]
            linestyle = linestyles[1]
            marker = "s"
        case ("jmcbtd", 4, False):
            color = greens[0]
            linestyle = linestyles[2]
            marker = "D"
        case ("jmcbtd", 1, True):
            color = oranges[0]
            linestyle = linestyles[3]
            marker = "o"
        case ("jmcbtd", 4, True):
            color = purples[0]
            linestyle = linestyles[4]
            marker = "^"

    # label = rf"_{names[algorithm]}, $K_d=${core_rank}, $\sigma$={sigma}"
    plot_fitted_polynomial(
        axs,
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_error"])),
        degree=3,
        color=color,
        marker=marker,
        markevery=10,
        markersize=5,
        linestyle=linestyle,
        # s=25,
        # label=label,
        # alpha=sigma if joint else 1.0,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )
axs.set_xlim(left=0.7, right=1.0)
axs.set_xlabel("Compression Ratio C")
# axs.grid(True, which="both", ls="--", lw=0.5)
axs.set_ylabel("Reconstruction Error [dB]")
axs.set_ylim(bottom=-30, top=-10)
axs.set_yticks(np.arange(-30, -5, 5))
zoom_window = (0.825, 0.9, -25, -21.5)
scaling = 2.6
rel_x = (zoom_window[1] - zoom_window[0]) / (axs.get_xlim()[1] - axs.get_xlim()[0])
rel_y = (zoom_window[3] - zoom_window[2]) / (axs.get_ylim()[1] - axs.get_ylim()[0])
inset_ax = axs.inset_axes([0.01, 0.52, rel_x * scaling, rel_y * scaling])
# inset_ax.set_facecolor("whitesmoke")
inset_ax.grid(True, which="both", ls="--", lw=0.5)
# inset_ax.set_xticks([])
# inset_ax.set_yticks([])
# move y-ticks to the right spine of the inset and place ticks inside
# inset_ax.yaxis.set_ticks_position("right")
# inset_ax.yaxis.set_label_position("right")
inset_ax.set_xticks(
    np.linspace(zoom_window[0], zoom_window[1], 5),
    labels=[],
    # labels=np.round(np.linspace(0.85, 0.9, 5), 2),
    path_effects=[withStroke(linewidth=1, foreground="white")],
    fontsize=8,
)
inset_ax.tick_params(
    axis="y",
    which="both",
    # labelleft=False,
    # labelright=True,
    direction="in",
    pad=2,
)
# also move x ticks inside
inset_ax.set_yticks(
    np.linspace(zoom_window[2], zoom_window[3], 6),
    labels=[],
    # labels=np.linspace(-25, -20, 6),
    path_effects=[withStroke(linewidth=1, foreground="white")],
    fontsize=8,
)
inset_ax.tick_params(
    axis="x",
    which="both",
    direction="in",
    pad=2,
)
for (algorithm, core_rank, joint, num_dim, nr_src, sigma), grp in agg_hparam_1.sort(
    ["joint", "core_rank"]
).group_by(["algorithm", "core_rank", "joint", "num_dim", "nr_src", "sigma"]):
    grp = grp.sort("c_ratio")
    match (algorithm, core_rank, joint):
        case ("jmcbtd", 1, False):
            color = greys[0]
            linestyle = linestyles[1]
            marker = "s"
            zorder = 5
        case ("jmcbtd", 4, False):
            color = greens[0]
            linestyle = linestyles[2]
            marker = "D"
            zorder = 3
        case ("jmcbtd", 1, True):
            color = oranges[sigmas.index(sigma)]
            linestyle = linestyles[3]
            marker = "o"
            zorder = 5
        case ("jmcbtd", 4, True):
            color = purples[sigmas.index(sigma)]
            linestyle = linestyles[4]
            marker = "^"
            zorder = 3

    label = rf"_{names[algorithm]}, $K_d=${core_rank}, $\sigma$={sigma}"
    inset_ax.plot(
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_error"])),
        color=color,
        marker=marker,
        linestyle="None",
        markersize=5,
        # linewidth=0.7,
        # s=25,
        label=label,
        # alpha=0.7,
        # alpha=sigma if joint else 1.0,
        path_effects=[withStroke(linewidth=1, foreground="white")],
        zorder=zorder,
    )
for (algorithm, core_rank, joint, num_dim, nr_src), grp in agg_hparam_1.sort(
    ["joint", "core_rank"]
).group_by(["algorithm", "core_rank", "joint", "num_dim", "nr_src"]):
    grp = grp.sort("c_ratio")
    match (algorithm, core_rank, joint):
        case ("jmcbtd", 1, False):
            color = greys[0]
            linestyle = linestyles[1]
            marker = "s"
        case ("jmcbtd", 4, False):
            color = greens[0]
            linestyle = linestyles[2]
            marker = "D"
        case ("jmcbtd", 1, True):
            color = oranges[0]
            linestyle = linestyles[3]
            marker = "o"
        case ("jmcbtd", 4, True):
            color = purples[0]
            linestyle = linestyles[4]
            marker = "^"

    label = rf"_{names[algorithm]}, $K_d=${core_rank}, $\sigma$={sigma}"
    plot_fitted_polynomial(
        inset_ax,
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_error"])),
        degree=3,
        color=color,
        linestyle=linestyle,
        linewidth=2,
        alpha=0.5,
        # marker=marker,
        # s=25,
        # label=label,
        # alpha=sigma if joint else 1.0,
        path_effects=[withStroke(linewidth=2, foreground="white")],
        zorder=2,
    )

# for the points within the inset, select the ones for core_rank=1, joint=True and for all of these
# get the blocks and find the corresponding points with joint=False and same blocks
agg_hparam_1_indiv_1 = (
    agg_hparam_1.filter(
        pl.col("joint") == False,
        pl.col("core_rank") == 1,
        pl.col("c_ratio").is_between(zoom_window[0], zoom_window[1]),
    )
    .sort("c_ratio")
    .unique(subset=["sigma"])
)
# print(20*np.log10(agg_hparam_1_indiv_1["mean_error"]))
for row in agg_hparam_1_indiv_1[:3].iter_rows():
    block = row[2]  # blocks
    sigma = row[7]  # sigma
    matching_indiv = agg_hparam_1.filter(
        pl.col("joint") == True,
        pl.col("core_rank") == 1,
        pl.col("blocks") == block,
        pl.col("sigma") == sigma,
    )
    inset_ax.plot(
        np.array([matching_indiv["c_ratio"][0], row[4]]),  # c_ratio
        np.array(
            [
                20 * np.log10(matching_indiv["mean_error"][0]),
                20 * np.log10(row[9]),  # mean_error
            ]
        ),
        color=oranges[sigmas.index(sigma)],
        linestyle=linestyles[1],
        linewidth=0.7,
        zorder=4,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )

inset_ax.set_xlim(left=zoom_window[0], right=zoom_window[1])
inset_ax.set_ylim(bottom=zoom_window[2], top=zoom_window[3])
patch = inset_ax.patch
patch.set_edgecolor("none")  # optional, cleaner
patch.set_path_effects(
    [
        SimplePatchShadow(offset=(2, -2), alpha=0.5),
        Normal(),  # draw the normal patch on top of the shadow
    ]
)

axs.legend(
    handles=[
        Line2D(
            [0],
            [0],
            color=greys[0],
            linestyle=linestyles[1],
            marker="s",
            lw=1,
            label="Indiv, $K_d$=1",
        ),
        Line2D(
            [0],
            [0],
            color=greens[0],
            linestyle=linestyles[2],
            marker="D",
            lw=1,
            label="Indiv, $K_d$=4",
        ),
        Line2D(
            [0],
            [0],
            color=oranges[0],
            linestyle=linestyles[3],
            marker="o",
            lw=1,
            label="Joint, $K_d$=1",
        ),
        Line2D(
            [0],
            [0],
            color=purples[0],
            linestyle=linestyles[4],
            marker="^",
            lw=1,
            label="Joint, $K_d$=4",
        ),
    ],
    fontsize=9,
    frameon=True,
    loc="lower right",
)

inset_ax.legend(
    handles=[
        Line2D([0], [0], color=grey_, marker="o", lw=0, label=r"$\sigma$=" + str(sigma_))
        for grey_, sigma_ in zip(greys, sigmas)
    ],
    fontsize=9,
    frameon=True,
    loc="upper left",
    ncols=3,
    columnspacing=0.2,
    handletextpad=0.1,
    borderpad=0.2,
    handlelength=1.2,
)

axs.indicate_inset_zoom(inset_ax, edgecolor="grey")
fig.savefig(
    os.path.join(
        figure_path, f"{exp_name}_reconstruction_error_vs_c_ratio_joint_vs_individual.pdf"
    ),
    bbox_inches="tight",
    dpi=300,
)
plt.show()
shutil.copy(
    os.path.join(
        figure_path, f"{exp_name}_reconstruction_error_vs_c_ratio_joint_vs_individual.pdf"
    ),
    os.path.join(
        "..",  # parent
        "latex",
        "plots",
        f"{exp_name}_reconstruction_error_vs_c_ratio_joint_vs_individual.pdf",
    ),
)

# %%
# #####################################################################################
# Plot reconstruction error comparison
# grid of plots for different num_dim
core_ranks = [1, 2, 4]
lightness_values = np.linspace(0.8, 0.5, len(core_ranks))
greys = plt.get_cmap("Greys")(lightness_values)
oranges = plt.get_cmap("Oranges")(lightness_values)
blues = plt.get_cmap("Blues")(lightness_values)
greens = plt.get_cmap("Greens")(lightness_values)
purples = plt.get_cmap("Purples")(lightness_values)

linestyles = {
    1: (0, ()),  # solid
    2: (0, (5, 5)),  # dashed
    4: (0, (3, 1, 1, 1)),  # dash-dot
    8: (0, (5, 1)),  # long dash
}

present_core_ranks = []
present_algorithms = []
BASE = ["algorithm", "core_rank", "num_dim", "c_ratio", "nr_src", "joint"]
agg_hparam_1 = (
    df.filter(
        pl.col("nr_src").is_in([nr_src]),
        pl.col("algorithm").is_in(["sbtd", "jmcbtd"]),
        pl.col("joint") == True,
        pl.col("core_rank").is_in(core_ranks),
    )
    .group_by(
        [
            "algorithm",
            "core_rank",
            "num_dim",
            "c_ratio",
            "nr_src",
            "joint",
            "sigma",
            "affinity_threshold",
        ]
    )
    .agg(pl.mean("error").alias("mean_error"))
)
agg_hparam_2 = (
    df.filter(
        pl.col("nr_src").is_in([nr_src]),
        pl.col("algorithm").is_in(["glram"]),
        pl.col("joint") == True,
    )
    .group_by(
        [
            "algorithm",
            "num_dim",
            "c_ratio",
            "nr_src",
            "joint",
            "sigma",
            "affinity_threshold",
        ]
    )
    .agg(pl.mean("error").alias("mean_error"))
)
best_hparam_1 = (
    agg_hparam_1.group_by(
        ["algorithm", "core_rank", "num_dim", "c_ratio", "nr_src", "joint"]
    )  # includes c_ratio, so we keep a point per c_ratio
    .agg(
        pl.col("mean_error").min().alias("mean_error"),
        # pl.col("sigma").sort_by(pl.col("mean_error")).first().alias("best_sigma"),
        # pl.col("affinity_threshold")
        # .sort_by(pl.col("mean_error"))
        # .first()
        # .alias("best_affinity_threshold"),
        # pl.col("core_rank").sort_by(pl.col("mean_error")).first().alias("best_core_rank"),
    )
    .sort(["algorithm", "core_rank", "num_dim", "joint", "nr_src", "c_ratio"])
)
best_hparam_2 = (
    agg_hparam_2.group_by(
        ["algorithm", "num_dim", "c_ratio", "nr_src", "joint"]
    )  # includes c_ratio, so we keep a point per c_ratio
    .agg(
        pl.col("mean_error").min().alias("mean_error"),
        # pl.col("sigma").sort_by(pl.col("mean_error")).first().alias("best_sigma"),
        # pl.col("affinity_threshold")
        # .sort_by(pl.col("mean_error"))
        # .first()
        # .alias("best_affinity_threshold"),
        # pl.col("core_rank").sort_by(pl.col("mean_error")).first().alias("best_core_rank"),
    )
    .sort(["algorithm", "num_dim", "joint", "nr_src", "c_ratio"])
)

if is_thesis:
    fig, axs = plt.subplots(
        4,
        1,
        figsize=utils.figureSizeFromPt(400, ratio=1.6),
        # sharex=True,
        gridspec_kw={"hspace": 0.15, "height_ratios": [1, 1, 1, 0.7]},
    )
else:
    fig, axs = plt.subplots(
        1,
        4,
        figsize=utils.figureSizeFromPt(800, ratio=0.18),
        sharey=True,
        gridspec_kw={"wspace": 0.15, "width_ratios": [1, 1, 1, 1]},
    )
for (algorithm, core_rank, joint, num_dim, nr_src), grp in best_hparam_1.sort(
    "core_rank"
).group_by(["algorithm", "core_rank", "joint", "num_dim", "nr_src"]):
    grp = grp.sort("c_ratio")
    # label = rf"{names[algorithm]}, $K_d=${core_rank}"
    match (algorithm):
        case "jmcbtd":
            color = oranges[core_ranks.index(core_rank)]
            marker = "o"
            linestyle = linestyles[core_rank]
        case "sbtd":
            color = blues[core_ranks.index(core_rank)]
            marker = "D"
            linestyle = linestyles[core_rank]

    axs_idx = num_dim - 3 if algorithm != "sbtd" else num_dim - 4
    plot_fitted_polynomial(
        axs[axs_idx],
        # axs[axs_idx].scatter(
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_error"])),
        degree=2,
        color=color,
        marker=marker,
        markersize=4,
        linestyle=linestyle,
        markevery=20,
        # s=10,
        # label=label,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )
    present_core_ranks.append(core_rank)
    present_algorithms.append(algorithm)
# GLRAM only
for (algorithm, joint, num_dim, nr_src), grp in best_hparam_2.group_by(
    ["algorithm", "joint", "num_dim", "nr_src"]
):
    match (algorithm):
        case "glram":
            color = "black"
            marker = "x"
            linestyle = linestyles[8]

    grp = grp.sort("c_ratio")
    # label = rf"{names[algorithm]}"
    for axs_idx in range(3):
        plot_fitted_polynomial(
            axs[axs_idx],
            # axs[axs_idx].scatter(
            np.array(grp["c_ratio"]),
            np.array(20 * np.log10(grp["mean_error"])),
            degree=2,
            color=color,
            marker=marker,
            markersize=4,
            linestyle=linestyle,
            markevery=20,
            path_effects=[withStroke(linewidth=1, foreground="white")],
        )
for i, d in enumerate([3, 4, 5]):
    # axs[i].set_title(f"D = {d}")
    axs[i].text(
        0.05,
        0.95,
        f"D = {d}",
        ha="left",
        va="top",
        transform=axs[i].transAxes,
        fontsize=11,
        fontfamily="sans-serif",
        path_effects=[withStroke(linewidth=2, foreground="white")],
    )
    axs[i].set_ylim(bottom=lower_lim, top=upper_lim)
    axs[i].set_xlim(left=0.75, right=1.0)
    axs[i].grid(True, which="both", ls="--", lw=0.5)
    if is_thesis:
        axs[i].set_ylabel("Reconstruction Error [dB]")
        # turn off x-axis tick labels for the first 2 plots
        if i < 2:
            axs[i].set_xticklabels([])

    else:
        axs[i].set_xlabel("Compression Ratio C")
if is_thesis:
    axs[i].set_xlabel("Compression Ratio C")
else:
    axs[0].set_ylabel("Reconstruction Error [dB]")

axs[3].axis("off")  # empty legend space
present_core_ranks = sorted(list(set(present_core_ranks)))
present_algorithms = sorted(list(set(present_algorithms)))
baseline_handle = Line2D(
    [0], [0], linestyle=linestyles[8], color="black", lw=2, label="GLRAM"
)
style_handles = [
    Line2D(
        [0],
        [0],
        linestyle=linestyles[core_rank],
        color=greys[core_ranks.index(core_rank)],
        label=rf"$K_d=$ {core_rank}",
    )
    for core_rank in present_core_ranks
]
color_handles = []
for present_alg in present_algorithms:
    marker = "o" if present_alg == "jmcbtd" else "D"
    color = oranges[0] if present_alg == "jmcbtd" else blues[0]
    color_handles.append(
        Line2D([0], [0], marker=marker, color=color, lw=2, label=names[present_alg])
    )
# color_handles = [
#     # Line2D([0], [0], color=colors["glram"], lw=3, label="GLRAM baseline"),
#     Line2D([0], [0], marker="o", color=oranges[0], lw=2, label=names['jmcbtd']) if "jmcbtd" in present_algorithms else None,
#     Line2D([0], [0], marker="D", color=blues[0], lw=2, label=names['sbtd']) if "sbtd" in present_algorithms else None,
# ]

if is_thesis:
    axs[3].text(
        0.02,
        0.75,
        plot_title,
        ha="left",
        va="top",
        fontsize=9,
        fontfamily="sans-serif",
        transform=axs[3].transAxes,
    )
    leg0 = axs[3].legend(
        handles=[baseline_handle],
        title="Baseline",
        title_fontproperties={"size": 9, "family": "sans-serif"},
        loc="upper center",
        frameon=False,
        borderaxespad=0.0,
        bbox_to_anchor=(0.8, 0.6),
        prop={"size": 9, "family": "sans-serif"},
    )
    axs[3].add_artist(leg0)  # keep the first when adding the second
    # axs[3].plot(
    #     [0.1, 0.9], [0.81, 0.81], color="gray", lw=0.8, ls="-", transform=axs[3].transAxes
    # )
    # axs[3].plot(
    #     [0.1, 0.9], [0.27, 0.27], color="gray", lw=0.8, ls="-", transform=axs[3].transAxes
    # )
    # axs[3].axhline(-, color="gray", lw=0.8, ls="-")
    leg1 = axs[3].legend(
        handles=style_handles,
        title="Core Rank",
        title_fontproperties={"size": 9, "family": "sans-serif"},
        loc="upper center",
        frameon=False,
        borderaxespad=0.0,
        bbox_to_anchor=(0.5, 0.6),
        prop={"size": 9, "family": "sans-serif"},
        # make row spacing tighter
        labelspacing=0.2,
        # ncol=3,
    )
    axs[3].add_artist(leg1)  # keep the first when adding the second

    axs[3].legend(
        handles=color_handles,
        title="Method",
        title_fontproperties={"size": 9, "family": "sans-serif"},
        loc="upper center",
        frameon=False,
        borderaxespad=0.0,
        bbox_to_anchor=(0.2, 0.6),
        prop={"size": 9, "family": "sans-serif"},
        # ncol=2,
    )
    rect = plt.Rectangle(
        (0, 0),
        1,
        0.8,
        transform=axs[3].transAxes,
        facecolor="lightgrey",
        edgecolor="none",
        alpha=0.2,
        zorder=-1,
    )
    axs[3].add_patch(rect)
else:
    axs[3].text(
        0.50,
        0.90,
        plot_title,
        ha="center",
        va="center",
        fontsize=9,
        fontfamily="sans-serif",
        transform=axs[3].transAxes,
    )
    # Put two stacked legends in the info panel
    leg0 = axs[3].legend(
        handles=[baseline_handle],
        title="Baseline",
        title_fontproperties={"size": 9, "family": "sans-serif"},
        loc="upper center",
        frameon=False,
        borderaxespad=0.0,
        bbox_to_anchor=(0.5, 0.25),
        prop={"size": 9, "family": "sans-serif"},
    )
    axs[3].add_artist(leg0)  # keep the first when adding the second
    axs[3].plot(
        [0.1, 0.9], [0.81, 0.81], color="gray", lw=0.8, ls="-", transform=axs[3].transAxes
    )
    axs[3].plot(
        [0.1, 0.9], [0.27, 0.27], color="gray", lw=0.8, ls="-", transform=axs[3].transAxes
    )
    # axs[3].axhline(-, color="gray", lw=0.8, ls="-")
    leg1 = axs[3].legend(
        handles=style_handles,
        title="Core Rank",
        title_fontproperties={"size": 9, "family": "sans-serif"},
        loc="upper center",
        frameon=False,
        borderaxespad=0.0,
        bbox_to_anchor=(0.75, 0.81),
        prop={"size": 9, "family": "sans-serif"},
    )
    axs[3].add_artist(leg1)  # keep the first when adding the second

    axs[3].legend(
        handles=color_handles,
        title="Method",
        title_fontproperties={"size": 9, "family": "sans-serif"},
        loc="upper center",
        frameon=False,
        borderaxespad=0.0,
        bbox_to_anchor=(0.25, 0.81),
        prop={"size": 9, "family": "sans-serif"},
    )
    rect = plt.Rectangle(
        (0, 0),
        1,
        1,
        transform=axs[3].transAxes,
        facecolor="lightgrey",
        edgecolor="none",
        alpha=0.2,
        zorder=-1,
    )
    axs[3].add_patch(rect)
fig.savefig(
    os.path.join(
        figure_path, f"{exp_name}_reconstruction_error_vs_c_ratio_thesis{is_thesis}.pdf"
    ),
    bbox_inches="tight",
    dpi=300,
)
plt.show()
shutil.copy(
    os.path.join(
        figure_path, f"{exp_name}_reconstruction_error_vs_c_ratio_thesis{is_thesis}.pdf"
    ),
    os.path.join(
        "..",  # parent
        "latex",
        "plots",
        f"{exp_name}_reconstruction_error_vs_c_ratio_thesis{is_thesis}.pdf",
    ),
)

# %% #####################################################################################
# joint TEE error plot
tee_fig, tee_axs = plt.subplots(
    1, 3, sharey=True, figsize=utils.figureSizeFromPt(400, ratio=0.4)
)
plt.close(tee_fig)

# %% #####################################################################################
# compute the tail error
core_ranks = [1, 2]
lightness_values = np.linspace(0.8, 0.5, len(core_ranks))
greys = plt.get_cmap("Greys")(lightness_values)
oranges = plt.get_cmap("Oranges")(lightness_values)
blues = plt.get_cmap("Blues")(lightness_values)
greens = plt.get_cmap("Greens")(lightness_values)
purples = plt.get_cmap("Purples")(lightness_values)

linestyles = {
    1: (0, ()),  # solid
    2: (0, (5, 5)),  # dashed
    4: (0, (3, 1, 1, 1)),  # dash-dot
    8: (0, (5, 1)),  # long dash
}

present_core_ranks = []
present_algorithms = []
agg_hparam_1 = (
    df.filter(
        pl.col("nr_src").is_in([nr_src]),
        pl.col("algorithm").is_in(["jmcbtd"]),
        pl.col("joint") == True,
        pl.col("core_rank").is_in(core_ranks),
        # pl.col("num_dim") == 3,
    )
    .group_by(
        [
            "algorithm",
            "core_rank",
            # "num_dim",
            "c_ratio",
            "nr_src",
            "joint",
            "sigma",
            "affinity_threshold",
        ]
    )
    .agg(
        pl.mean("error").alias("mean_error"),
        pl.mean("tail_edc_error").alias("mean_tail_error"),
    )
)
agg_hparam_2 = (
    df.filter(
        pl.col("nr_src").is_in([nr_src]),
        pl.col("algorithm").is_in(["glram"]),
        pl.col("joint") == True,
    )
    .group_by(
        [
            "algorithm",
            # "num_dim",
            "c_ratio",
            "nr_src",
            "joint",
            "sigma",
            "affinity_threshold",
        ]
    )
    .agg(
        pl.mean("error").alias("mean_error"),
        pl.mean("tail_edc_error").alias("mean_tail_error"),
    )
)
best_hparam_1 = (
    agg_hparam_1.group_by(
        ["algorithm", "core_rank", "c_ratio", "nr_src", "joint"]
    )  # includes c_ratio, so we keep a point per c_ratio
    .agg(
        pl.col("mean_error").min().alias("mean_error"),
        pl.col("mean_tail_error").min().alias("mean_tail_error"),
    )
    .sort(["algorithm", "core_rank", "joint", "nr_src", "c_ratio"])
)
best_hparam_2 = (
    agg_hparam_2.group_by(
        ["algorithm", "c_ratio", "nr_src", "joint"]
    )  # includes c_ratio, so we keep a point per c_ratio
    .agg(
        pl.col("mean_error").min().alias("mean_error"),
        pl.col("mean_tail_error").min().alias("mean_tail_error"),
    )
    .sort(["algorithm", "joint", "nr_src", "c_ratio"])
)

fig, ax = plt.subplots(
    1,
    1,
    figsize=utils.figureSizeFromPt(400, ratio=0.5),
)
for (algorithm, core_rank, joint, nr_src), grp in best_hparam_1.sort(
    "core_rank"
).group_by(["algorithm", "core_rank", "joint", "nr_src"]):
    grp = grp.sort("c_ratio")
    # label = rf"{names[algorithm]}, $K_d=${core_rank}"
    match (algorithm):
        case "jmcbtd":
            color = oranges[core_ranks.index(core_rank)]
            marker = "o"
            linestyle = linestyles[core_rank]
        case "sbtd":
            color = blues[core_ranks.index(core_rank)]
            marker = "D"
            linestyle = linestyles[core_rank]

    plot_fitted_polynomial(
        ax,
        # ax.scatter(
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_tail_error"])),
        degree=1,
        color=color,
        marker=marker,
        markersize=4,
        linestyle=linestyle,
        markevery=20,
        # s=10,
        # label=label,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )
    plot_fitted_polynomial(
        tee_axs[axs_nr_tee],
        # ax.scatter(
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_tail_error"])),
        degree=1,
        color=color,
        marker=marker,
        markersize=4,
        linestyle=linestyle,
        markevery=20,
        # s=10,
        # label=label,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )
    present_core_ranks.append(core_rank)
    present_algorithms.append(algorithm)
# GLRAM only
for (algorithm, joint, nr_src), grp in best_hparam_2.group_by(
    ["algorithm", "joint", "nr_src"]
):
    match (algorithm):
        case "glram":
            color = "black"
            marker = "x"
            linestyle = linestyles[8]

    grp = grp.sort("c_ratio")
    # label = rf"{names[algorithm]}"
    plot_fitted_polynomial(
        ax,
        # ax.scatter(
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_tail_error"])),
        degree=1,
        color=color,
        marker=marker,
        markersize=4,
        linestyle=linestyle,
        markevery=20,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )
    plot_fitted_polynomial(
        tee_axs[axs_nr_tee],
        # ax.scatter(
        np.array(grp["c_ratio"]),
        np.array(20 * np.log10(grp["mean_tail_error"])),
        degree=1,
        color=color,
        marker=marker,
        markersize=4,
        linestyle=linestyle,
        markevery=20,
        path_effects=[withStroke(linewidth=1, foreground="white")],
    )
ax.set_xlabel("Compression Ratio C")
ax.set_ylabel("TEError [dB]")

present_core_ranks = sorted(list(set(present_core_ranks)))
present_algorithms = sorted(list(set(present_algorithms)))
baseline_handle = Line2D(
    [0], [0], linestyle=linestyles[8], color="black", lw=2, label="GLRAM"
)
style_handles = [
    Line2D(
        [0],
        [0],
        linestyle=linestyles[core_rank],
        color=greys[core_ranks.index(core_rank)],
        label=rf"$K_d=$ {core_rank}",
    )
    for core_rank in present_core_ranks
]
color_handles = []
for present_alg in present_algorithms:
    marker = "o" if present_alg == "jmcbtd" else "D"
    color = oranges[0] if present_alg == "jmcbtd" else blues[0]
    color_handles.append(
        Line2D([0], [0], marker=marker, color=color, lw=2, label=names[present_alg])
    )

ax.legend(handles=[baseline_handle] + color_handles + style_handles)

fig.savefig(
    os.path.join(figure_path, f"{exp_name}_tail_error_vs_c_ratio_thesis{is_thesis}.pdf"),
    bbox_inches="tight",
    dpi=300,
)
fig.show()
shutil.copy(
    os.path.join(figure_path, f"{exp_name}_tail_error_vs_c_ratio_thesis{is_thesis}.pdf"),
    os.path.join(
        "..",  # parent
        "latex",
        "plots",
        f"{exp_name}_tail_error_vs_c_ratio_thesis{is_thesis}.pdf",
    ),
)

# %%
for i, ax in enumerate(tee_axs):
    if i == 0:
        ax.set_ylabel("Tail Envelope Error [dB]")
        ax.set_title("Simulated - near", fontsize=9, family="sans-serif")
    if i == 1:
        ax.set_xlabel("Compression Ratio")
        ax.set_title("Simulated - far", fontsize=9, family="sans-serif")
    if i == 2:
        ax.set_title("ChurchIR", fontsize=9, family="sans-serif")
    ax.set_xlim(0.75, 1.0)
    ax.set_ylim(-5, 20)
    ax.grid(True)
baseline_handle = Line2D(
    [0], [0], linestyle=linestyles[8], color="black", lw=2, label="GLRAM"
)
style_handles = [
    Line2D(
        [0],
        [0],
        linestyle=linestyles[core_rank],
        color=greys[core_ranks.index(core_rank)],
        label=rf"$K_d=$ {core_rank}",
    )
    for core_rank in present_core_ranks
]
color_handles = []
for present_alg in present_algorithms:
    marker = "o" if present_alg == "jmcbtd" else "D"
    color = oranges[0] if present_alg == "jmcbtd" else blues[0]
    color_handles.append(
        Line2D([0], [0], marker=marker, color=color, lw=2, label=names[present_alg])
    )
tee_axs[1].legend(
    handles=style_handles,
    prop={"size": 9, "family": "sans-serif"},
)
tee_axs[0].legend(
    handles=[baseline_handle] + color_handles,
    prop={"size": 9, "family": "sans-serif"},
)
display(tee_fig)
tee_fig.savefig(
    os.path.join(figure_path, f"tail_error_vs_c_ratio.pdf"),
    bbox_inches="tight",
    dpi=300,
)
shutil.copy(
    os.path.join(figure_path, f"tail_error_vs_c_ratio.pdf"),
    os.path.join(
        "..",  # parent
        "latex",
        "plots",
        f"tail_error_vs_c_ratio.pdf",
    ),
)
# %% #####################################################################################
# Load the pickle files from the experiment path, get decomposition parameters, cast to
# float of specific precision and compute reconstruction error

import btd_batch

dtypes = [
    th.float32,
    th.float16,
    th.float8_e4m3fn,
    th.float8_e5m2,
]

dtype_names = {
    th.float32: "float32",
    th.float16: "float16",
    th.float8_e4m3fn: "float8_e4m3fn",
    th.float8_e5m2: "float8_e5m2",
}
rows = []
for alg in os.listdir(data_path):
    print(alg)
    for file_name in os.listdir(os.path.join(data_path, alg)):
        print(file_name)
        data = pickle.load(open(os.path.join(data_path, alg, file_name), "rb"))
        n_s = data["n_s"][1:] if alg == "sbtd" else data["n_s"]
        num_dim = len(n_s)
        core_rank = data.get("core_rank", 0)
        c_ratio = data["c_ratio"]
        mc_run = data["mc_run"]
        blocks = data["blocks"]
        nr_src = data.get("nr_src", 0)
        true_rirs = data["rirs_true"]
        true_tensor = th.stack(
            [rir.reshape(n_s) for rir in true_rirs],
            dim=0,
        )
        for dtype_ in dtypes:
            if alg == "glram":
                Ls = data["Ls"]
                Rs = data["Rs"]
                D = data["D"]
                D_q = D.to(dtype_).to(th.float32)
                error_ = []
                for i in range(len(Ls)):
                    L_ = Ls[i]
                    R_ = Rs[i]
                    L_q = L_.to(dtype_).to(th.float32)
                    R_q = R_.to(dtype_).to(th.float32)
                    rir_ = (L_q @ D_q[:, :, i] @ R_q.T).flatten()
                    error_.append(utils.NM(rir_, true_rirs[i]))
                error = np.mean(error_)
            else:
                cores = data["cores"]
                factors = data["factors"]
                cores_q = cores.to(dtype_).to(th.float32)
                factors_q = [factor_q.to(dtype_).to(th.float32) for factor_q in factors]
                error = btd_batch.compute_errors(
                    true_tensor, cores_q, *factors_q, batch_dims=0 if alg == "sbtd" else 1
                )
                error = error.mean().item()
            print(f"type: {dtype_}, error: {error}")

            rows.append(
                {
                    "alg": alg,
                    "num_dim": num_dim,
                    "n_s": list(n_s),
                    "blocks": blocks,
                    "core_rank": core_rank,
                    "c_ratio": c_ratio,
                    "mc_run": mc_run,
                    "nr_src": nr_src,
                    "dtype": dtype_names[dtype_],
                    "error": error,
                    "file_name": file_name,
                }
            )
df_float = pl.DataFrame(rows)
print(df_float)

# %%
# plot error over compression rate, normalized for 32 bit. I.e., the relative error
# impused by the quantization.

num_dims = [3, 4, 5]
lightness_values = np.linspace(0.8, 0.5, len(num_dims))
greys = plt.get_cmap("Greys")(lightness_values)
oranges = plt.get_cmap("Oranges")(lightness_values)
blues = plt.get_cmap("Blues")(lightness_values)
greens = plt.get_cmap("Greens")(lightness_values)
purples = plt.get_cmap("Purples")(lightness_values)

linestyles = {
    # 3: (0, ()),  # solid
    # 4: (0, (5, 5)),  # dashed
    # 5: (0, (3, 1, 1, 1)),  # dash-dot
    # 8: (0, (5, 1)),  # long dash
    # th.float32: "float32",
    "float16": (0, ()),
    "float8_e4m3fn": (0, (5, 2)),
    "float8_e5m2": (0, (3, 1, 1, 1)),
}

id_cols = [
    "alg",
    "num_dim",
    # "core_rank",
    "mc_run",
    "nr_src",
    "c_ratio",
]

eps = 1e-12

df_norm = (
    df_float.with_columns(
        pl.when(pl.col("dtype") == "float32")
        .then(pl.col("error"))
        .otherwise(None)
        .alias("error_float32_tmp")
    )
    .with_columns(
        pl.col("error_float32_tmp").median().over(id_cols).alias("error_float32")
    )
    .drop("error_float32_tmp")
    .with_columns(
        (pl.col("error") / pl.max_horizontal(pl.col("error_float32"), pl.lit(eps))).alias(
            "error_ratio"
        ),
        (pl.col("error") - pl.col("error_float32")).alias("error_delta"),
    )
    .with_columns(pl.col("error_ratio").log(base=2).alias("log2_error_ratio"))
)
df_effect = df_norm.filter(pl.col("dtype") != "float32")

fig, axs = plt.subplots(1, 3, figsize=utils.figureSizeFromPt(400, ratio=0.4), sharey=True)
for (alg, dtype, num_dim), g in df_effect.group_by(["alg", "dtype", "num_dim"]):
    g = g.sort("c_ratio")
    match (alg):
        case "jmcbtd":
            color = oranges[0]
            marker = "o"
            linestyle = linestyles[dtype]
            zorder = 5
            markersize = 4
        case "sbtd":
            color = blues[0]
            marker = "D"
            linestyle = linestyles[dtype]
            zorder = 4
            markersize = 4
        case "glram":
            color = "black"
            marker = "x"
            linestyle = linestyles[dtype]
            zorder = 3
            markersize = 5

    if alg == "glram":
        for ax in axs:
            plot_fitted_polynomial(
                ax,
                np.array(g["c_ratio"]),
                np.array(g["log2_error_ratio"]),
                degree=2,
                color=color,
                marker=marker,
                markersize=markersize,
                linewidth=1.8,
                linestyle=linestyle,
                markevery=15,
                path_effects=[withStroke(linewidth=1, foreground="white")],
                zorder=zorder,
            )
    else:
        plot_fitted_polynomial(
            axs[num_dims.index(num_dim)],
            np.array(g["c_ratio"]),
            np.array(g["log2_error_ratio"]),
            degree=2,
            color=color,
            marker=marker,
            markersize=markersize,
            linewidth=1.8,
            linestyle=linestyle,
            markevery=15,
            path_effects=[withStroke(linewidth=1, foreground="white")],
            zorder=zorder,
        )
        axs[num_dims.index(num_dim)].set_title(rf"D = {num_dim}", fontsize=9)


for i, ax in enumerate(axs):
    if i == 1:
        ax.set_xlabel("Compression Ratio")
    if i == 0:
        ax.set_ylabel(r"Log Error Ratio")
    ax.grid(True)
    ax.set_xlim(0.75, 1.0)
    ax.set_xticks([0.8, 0.9, 1.0])
    ax.set_ylim(-0.1, 2.0)

style_handles = [
    Line2D(
        [0],
        [0],
        linestyle=linestyles[dtype_name],
        lw=1.2,
        color=greys[0],
        label=dtype_name.replace("loat", "").replace("fn", ""),
    )
    for dtype, dtype_name in dtype_names.items()
    if dtype_name != "float32"
]
color_handles = []
color_handles.append(
    Line2D([0], [0], marker="o", color=oranges[0], lw=0, label=names["jmcbtd"])
)
color_handles.append(
    Line2D([0], [0], marker="D", color=blues[0], lw=0, label=names["sbtd"])
)
color_handles.append(
    Line2D([0], [0], marker="x", color=greys[0], lw=0, label=names["glram"])
)

# ax.legend(handles=[baseline_handle] + color_handles + style_handles)
axs[0].legend(
    handles=color_handles,
    handlelength=1.8,
    prop={"size": 8, "family": "sans-serif"},
)
axs[1].legend(
    handles=style_handles,
    handlelength=1.8,
    prop={"size": 8, "family": "sans-serif"},
)

fig.savefig(
    os.path.join(figure_path, f"{exp_name}_float_sensitivity.pdf"),
    bbox_inches="tight",
    dpi=300,
)
plt.show()
shutil.copy(
    os.path.join(figure_path, f"{exp_name}_float_sensitivity.pdf"),
    os.path.join(
        "..",  # parent
        "latex",
        "plots",
        f"{exp_name}_float_sensitivity.pdf",
    ),
)


# %% #####################################################################################
# Plot error over spatial dimensions for compact array
# fig, ax = plt.subplots(figsize=utils.figureSizeFromPt(400, ratio=0.75))
experiment_path = "results/20251023-104858_joint_compression_compact_array_center"
config = json.load(open(os.path.join(experiment_path, "config.json")))
df = (
    load_results_to_polars(data_path)
    .with_columns(
        pl.int_ranges(0, pl.col("error_series").list.len()).alias(
            "mic_ind"
        ),  # list[int] per row
        pl.col("nr_src").fill_null(0),
    )
    .explode(["error_series", "mic_ind"])  # align-wise explode
    .rename({"error_series": "error"})  # scalar float per row
    .with_columns(pl.col("error").cast(pl.Float64))
)
margin = config["parameters"]["margin"]
nx = config["parameters"]["nx"]
ny = config["parameters"]["ny"]
z_plane = config["parameters"]["z_plane"]
room_dim = config["parameters"]["room_dim"]
rt60 = config["parameters"]["rt60"]
source_positions = np.array(config["parameters"]["source_positions"])
nr_srcs = source_positions.shape[0]
nr_mics = nx * ny
x_vals = np.linspace(margin, room_dim[0] - margin, nx)
y_vals = np.linspace(margin, room_dim[1] - margin, ny)
xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
mic_positions = np.vstack([xx.ravel(), yy.ravel(), np.full(xx.size, z_plane)]).T

# %%
target_c_ratio = 0.85
comparisons = [
    {
        "algorithm": "jmcbtd",
        "core_rank": 1,
        "num_dim": 4,
        "joint": True,
        "c_ratio": target_c_ratio,
        "affinity_threshold": 0.4,
        "sigma": 0.5,
    },
    {
        "algorithm": "sbtd",
        "core_rank": 1,
        "num_dim": 5,
        "joint": True,
        "c_ratio": target_c_ratio,
    },
    {
        "algorithm": "glram",
        "num_dim": 2,
        "joint": True,
        "c_ratio": target_c_ratio,
    },
]

fig = plt.figure(figsize=utils.figureSizeFromPt(400, ratio=6.25 / 8))

gs = gridspec.GridSpec(
    7, 8, width_ratios=[1] * 8, height_ratios=[1] * 6 + [0.25], wspace=0.3, hspace=0.2
)
# room_setup_ax = fig.add_subplot(gs[0:6, 0:6])
error_ax = {
    0: {  # first source
        "jmcbtd": fig.add_subplot(gs[0:2, 0:2]),
        "sbtd": fig.add_subplot(gs[2:4, 0:2]),
        "glram": fig.add_subplot(gs[4:6, 0:2]),
    },
    1: {  # second source
        "jmcbtd": fig.add_subplot(gs[0:2, 2:4]),
        "sbtd": fig.add_subplot(gs[2:4, 2:4]),
        "glram": fig.add_subplot(gs[4:6, 2:4]),
    },
}
rir_ax = {
    "jmcbtd": fig.add_subplot(gs[0:2, 4:8]),
    "sbtd": fig.add_subplot(gs[2:4, 4:8]),
    "glram": fig.add_subplot(gs[4:6, 4:8]),
}
colorbar_ax = {
    0: fig.add_subplot(gs[6, 0:2]),
    1: fig.add_subplot(gs[6, 2:4]),
}
time_ax = fig.add_subplot(gs[6, 4:8])

# ax = room_setup_ax
# ax.text(
#     0.1, 7.9,
#     fr"Room Setup $RT_{{{60}}}$ = {0.53:.2f}s",
#     va="top",
#     ha="left",
#     color="black",
#     fontdict={"family": "sans-serif", "weight": "normal"},
#     fontsize=9,
#     # path_effects=[withStroke(linewidth=2, foreground="white")],
# )
# ax.scatter(
#     mic_positions[:, 0],
#     mic_positions[:, 1],
#     marker=".",
#     color="k",
#     s=5,
#     label="Microphone",
# )
# ax.text(
#     mic_positions[63, 0]+0.1,
#     mic_positions[63, 1]+0.1,
#     f"Microphone array",
#     va="bottom",
#     ha="left",
#     color="black",
#     fontdict={"family": "sans-serif", "weight": "normal"},
#     fontsize=9,
#     # path_effects=[withStroke(linewidth=2, foreground="white")],
# )
# for nr_src in [0,1]:
#     source_position = source_positions[nr_src]
#     ax.scatter(
#         source_position[0],
#         source_position[1],
#         marker="+",
#         color="red",
#         s=100,
#         label="Source",
#     )
#     ax.text(
#         source_position[0]+0.1,
#         source_position[1]+0.1,
#         f"Source {nr_src+1}",
#         va="bottom",
#         ha="left",
#         color="red",
#         fontdict={"family": "sans-serif", "weight": "normal"},
#         fontsize=9,
#         path_effects=[withStroke(linewidth=2, foreground="white")],
#     )
# # Draw the room outline
# room_outline = np.array(
#     [
#         [0, 0],
#         [room_dim[0], 0],
#         [room_dim[0], room_dim[1]],
#         [0, room_dim[1]],
#         [0, 0],
#     ]
# )
# ax.plot(room_outline[:, 0], room_outline[:, 1], "k-", linewidth=1.5)
# ax.axis("equal")
# for spine in ax.spines.values():
#     spine.set_visible(False)
# ax.set_xlabel("x [m]")
# ax.set_ylabel("y [m]")


target_c_ratio = 0.9
compare_rir_idx = 12
vminmax = [(-40, -10), (-10, -4)]
for comp in comparisons:
    algorithm = comp["algorithm"]
    nr_src = comp.get("nr_src", 0)
    joint = comp.get("joint", True)
    core_rank = comp.get("core_rank", 1)
    num_dim = comp.get("num_dim", 4)
    affinity_threshold = comp.get("affinity_threshold", None)
    sigma = comp.get("sigma", None)
    for nr_src in [0, 1]:
        room_error_filt = df.filter(
            pl.col("nr_src") == nr_src,
            pl.col("algorithm").is_in([algorithm]),
            pl.col("joint") == joint,
            (
                pl.col("core_rank") == core_rank
                if algorithm in ["jmcbtd", "sbtd"]
                else pl.lit(True)
            ),
            pl.col("num_dim") == num_dim,
            pl.col("c_ratio").is_close(target_c_ratio, abs_tol=1e-1),
            (
                pl.col("affinity_threshold") == affinity_threshold
                if algorithm == "jmcbtd"
                else pl.lit(True)
            ),
            pl.col("sigma") == sigma if algorithm == "jmcbtd" else pl.lit(True),
        )
        room_error = (
            room_error_filt.group_by(["mic_ind"])
            .agg(pl.mean("error").alias("mean_error"))
            .sort("mic_ind")
        )
        reconstruction_error = room_error["mean_error"].to_numpy()
        source_position = source_positions[nr_src]
        ax = error_ax[nr_src][algorithm]
        ax.tricontourf(
            mic_positions[:, 0],
            mic_positions[:, 1],
            20 * np.log10(reconstruction_error),
            levels=20,
            origin="lower",
            cmap="viridis",
            vmin=vminmax[nr_src][0],
            vmax=vminmax[nr_src][1],
        )
        ax.scatter(
            mic_positions[:, 0],
            mic_positions[:, 1],
            marker=".",
            color="k",
            s=1,
            label="Microphone",
        )
        ax.scatter(
            source_position[0],
            source_position[1],
            marker="+",
            color="red",
            s=100,
            label="Source",
        )
        if nr_src == 1:
            ax.scatter(
                mic_positions[compare_rir_idx, 0],
                mic_positions[compare_rir_idx, 1],
                marker="o",
                edgecolor="red",
                facecolor="none",
                s=50,
            )
        ax.axis("equal")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(3.48, room_dim[0] - 3.48)
        ax.set_ylim(3.48, room_dim[1] - 3.48)
        if nr_src == 0:
            ax.text(
                -0.1,
                0.5,
                f"{names[algorithm]}",
                va="center",
                ha="center",
                rotation=90,
                color="black",
                fontdict={"family": "sans-serif", "weight": "normal"},
                fontsize=9,
                transform=ax.transAxes,
                path_effects=[withStroke(linewidth=2, foreground="white")],
            )
        if algorithm == "jmcbtd":
            ax.text(
                0.5,
                1.1,
                f"Source {"near" if nr_src==0 else "far"}",
                va="top",
                ha="center",
                color="black",
                fontdict={"family": "sans-serif", "weight": "normal"},
                fontsize=9,
                transform=ax.transAxes,
                path_effects=[withStroke(linewidth=2, foreground="white")],
            )
    room_error_file = (
        df.filter(
            pl.col("nr_src") == 1,
            pl.col("algorithm").is_in([algorithm]),
            pl.col("joint") == joint,
            (
                pl.col("core_rank") == core_rank
                if algorithm in ["jmcbtd", "sbtd"]
                else pl.lit(True)
            ),
            pl.col("num_dim") == num_dim,
            pl.col("c_ratio").is_close(target_c_ratio, abs_tol=1e-1),
            (
                pl.col("affinity_threshold") == affinity_threshold
                if algorithm == "jmcbtd"
                else pl.lit(True)
            ),
            pl.col("sigma") == sigma if algorithm == "jmcbtd" else pl.lit(True),
        )
        .group_by(["file"])
        .agg(pl.mean("error").alias("mean_error"))
        .sort("file")
    )
    file_name = room_error_file["file"][0]
    data = pickle.load(open(os.path.join(data_path, algorithm, file_name), "rb"))
    rir_true = data["rirs_true"][compare_rir_idx].flatten()
    if algorithm == "glram":  # why am I retarded
        rir_recon = data["rirs_reconstructed"][compare_rir_idx].flatten()
    elif algorithm == "sbtd":
        rir_recon = data["reconstructed_rirs"][compare_rir_idx].flatten()
    else:
        rir_recon = data["reconstructed_rirs_cl"][compare_rir_idx].flatten()
    ax = rir_ax[algorithm]
    match algorithm:
        case "jmcbtd":
            color = oranges[2]
        case "sbtd":
            color = blues[2]
        case "glram":
            color = greys[2]
    time_axis = np.arange(rir_true.shape[0]) / config["parameters"]["fs"]
    ax.plot(
        time_axis,
        rir_true,
        color="black",
        linestyle="solid",
    )
    ax.plot(
        time_axis,
        rir_recon,
        # color=colors[algorithm],
        color=color,
        alpha=1,
    )
    ax.set_xlim(0, 0.3)
    # if algorithm == "glram":
    #     ax.set_xlabel("Time [s]")
    # else:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
for spine in time_ax.spines.values():
    spine.set_visible(False)
time_ax.set_xlim(0, 0.3)
time_ax.set_yticks([])
time_ax.set_xlabel("Time [s]")


inner_cax = colorbar_ax[0].inset_axes([0.07, 0.0, 0.86, 1.0])
colorbar_ax[0].axis("off")
cbar_1 = plt.colorbar(
    # error_ax[0]["jmcbtd"].collections[0],
    ScalarMappable(
        cmap="viridis", norm=Normalize(vmin=vminmax[0][0], vmax=vminmax[0][1])
    ),
    cax=inner_cax,
    orientation="horizontal",
)
cbar_1.set_label("                           Reconstruction Error [dB]")
cbar_1.ax.tick_params(labelsize=8)
cbar_1.set_ticks([-40, -30, -20, -10])
inner_cax = colorbar_ax[1].inset_axes([0.07, 0.0, 0.86, 1.0])
colorbar_ax[1].axis("off")
cbar_2 = plt.colorbar(
    # error_ax[1]["jmcbtd"].collections[0],
    ScalarMappable(
        cmap="viridis", norm=Normalize(vmin=vminmax[1][0], vmax=vminmax[1][1])
    ),
    cax=inner_cax,
    orientation="horizontal",
)
cbar_2.ax.tick_params(labelsize=8)
cbar_2.set_ticks([-10, -7, -4])
# cbar.set_label("Reconstruction Error [dB]")
fig.savefig(
    os.path.join(figure_path, f"{exp_name}_setup_and_error_examples.pdf"),
    bbox_inches="tight",
    dpi=300,
)
shutil.copy(
    os.path.join(figure_path, f"{exp_name}_setup_and_error_examples.pdf"),
    os.path.join(
        "..",  # parent
        "latex",
        "plots",
        f"{exp_name}_setup_and_error_examples.pdf",
    ),
)
plt.show()
