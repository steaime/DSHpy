"""Correlation decay analysis: maps of relaxation times from correlation maps.

Correlation maps (one image sequence per time delay tau) are coarse-grained over
NxN pixels and M frames, then a stretched exponential is fitted to the decay of
the correlation with tau in every coarse-grained pixel ("metapixel") and time.
Main function: correlation_decay_analysis().

These functions were in PostProcFunctions, which still exposes them.
"""
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import gamma


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def stretched_exp(tau, rel_time, p, B=0.0, A=1.0):
    """B + (A - B) * exp(-(tau / rel_time) ** p)"""
    return B + (A - B) * np.exp(-(np.asarray(tau) / rel_time) ** p)


# --------------------------------------------------------------------------
# Step 1: streaming coarse-graining
# --------------------------------------------------------------------------
def _block_sum(img, N):
    ny, nx = img.shape[0] // N, img.shape[1] // N
    return img[:ny * N, :nx * N].reshape(ny, N, nx, N).sum(axis=(1, 3))


def _get_image(seq, j):
    return np.squeeze(np.asarray(seq.GetImage(j), dtype=np.float64))


def coarse_grain_to_raw(cmap_list, frame_start, frame_stop, N, M, raw_path,
                        verbose=True):
    """
    Average the correlation over NxN pixels and M consecutive frames, one
    sequence at a time (only M images are ever read per grid cell, and only
    one 2D accumulator is kept in RAM). Writes a float32 raw file with layout
    [i_tau, j_T, k, l]. Incomplete last frame bin is dropped. Non-finite
    pixels are ignored in the averages. Frames that do not exist in a given
    sequence (IndexError) are skipped.

    Returns (n_T, ny, nx, frame_bins) where frame_bins[j] is the array of
    frame indices belonging to coarse time j.
    """
    n_tau = len(cmap_list)
    n_T = (frame_stop - frame_start) // M
    if n_T < 1:
        raise ValueError("frame range shorter than one bin of M frames")
    frame_bins = [np.arange(frame_start + b * M, frame_start + (b + 1) * M)
                  for b in range(n_T)]

    first = _get_image(cmap_list[0], frame_start)
    if first.ndim != 2:
        raise ValueError(f"GetImage must return a 2D image, got shape {first.shape}")
    ny, nx = first.shape[0] // N, first.shape[1] // N

    with open(raw_path, "wb") as f:
        for i in range(n_tau):
            block = np.full((n_T, ny, nx), np.nan, dtype=np.float32)
            for b, frames in enumerate(frame_bins):
                acc = np.zeros(first.shape)
                cnt = np.zeros(first.shape)
                for j in frames:
                    try:
                        img = _get_image(cmap_list[i], int(j))
                    except IndexError:
                        continue
                    ok = np.isfinite(img)
                    acc[ok] += img[ok]
                    cnt += ok
                s, c = _block_sum(acc, N), _block_sum(cnt, N)
                with np.errstate(invalid="ignore", divide="ignore"):
                    block[b] = np.where(c > 0, s / c, np.nan)
            block.tofile(f)
            if verbose:
                print(f"[coarse-graining] sequence {i + 1}/{n_tau} done")
    return n_T, ny, nx, frame_bins


# --------------------------------------------------------------------------
# Step 2: fitting
# --------------------------------------------------------------------------
def _fit_chunk(args):
    """Fit a chunk of curves. curves: (n, n_tau). Returns (n, 5):
    rel_time, p, B, A, msr (NaN where the fit is impossible/failed)."""
    (curves, tau, fit_B, fit_A, B_init, A_init, p_init,
     B_bounds, A_bounds, p_bounds, rt_bounds) = args

    n_free = 2 + int(fit_B) + int(fit_A)
    lo = [np.log10(rt_bounds[0]), p_bounds[0]]
    hi = [np.log10(rt_bounds[1]), p_bounds[1]]
    if fit_B:
        lo.append(B_bounds[0]); hi.append(B_bounds[1])
    if fit_A:
        lo.append(A_bounds[0]); hi.append(A_bounds[1])
    lo, hi = np.array(lo, float), np.array(hi, float)

    out = np.full((curves.shape[0], 5), np.nan)
    inv_e = 1.0 / np.e

    for n, y_all in enumerate(curves):
        m = np.isfinite(y_all)
        if m.sum() < n_free + 1:
            continue
        t, y = tau[m], y_all[m]

        # first guess: first point where the correlation falls below 1/e
        below = np.nonzero(y < inv_e)[0]
        rt0 = t[below[0]] if below.size else t[-1]
        rt0 = np.clip(rt0, *rt_bounds)

        x0 = [np.log10(rt0), p_init]
        if fit_B:
            x0.append(B_init)
        if fit_A:
            x0.append(A_init)
        x0 = np.clip(x0, lo, hi)

        def unpack(x):
            rt, p = 10.0 ** x[0], x[1]
            k = 2
            B, A = B_init, A_init
            if fit_B:
                B = x[k]; k += 1
            if fit_A:
                A = x[k]
            return rt, p, B, A

        def resid(x):
            rt, p, B, A = unpack(x)
            return stretched_exp(t, rt, p, B, A) - y

        try:
            sol = least_squares(resid, x0, bounds=(lo, hi), method="trf")
        except Exception:
            continue
        rt, p, B, A = unpack(sol.x)
        out[n] = (rt, p, B, A, np.mean(sol.fun ** 2))
    return out


def fit_stretched_exponential(cmap4d, tau, fit_A=False, fit_B=False,
                              A_init=1.0, B_init=0.0, p_init=1.0,
                              A_bounds=(0.95, 1.05), B_bounds=(-0.05, 0.25),
                              p_bounds=(0.8, 2.0), rel_time_bounds=(0.01, 10.0),
                              n_jobs=1, chunk_size=2000, verbose=True):
    """
    cmap4d: [n_tau, n_T, ny, nx]. Returns dict of 3D arrays [n_T, ny, nx].
    If fit_A / fit_B are False, A / B are fixed to A_init / B_init
    (defaults 1 and 0).
    """
    tau = np.asarray(tau, float)
    n_tau, n_T, ny, nx = cmap4d.shape
    # one curve per row: (n_T*ny*nx, n_tau)
    curves = np.ascontiguousarray(
        cmap4d.reshape(n_tau, -1).T.astype(np.float64))
    n_curves = curves.shape[0]

    common = (tau, fit_B, fit_A, B_init, A_init, p_init,
              B_bounds, A_bounds, p_bounds, rel_time_bounds)
    chunks = [(curves[s:s + chunk_size],) + common
              for s in range(0, n_curves, chunk_size)]

    if n_jobs == 1:
        results = []
        for c, ch in enumerate(chunks):
            results.append(_fit_chunk(ch))
            if verbose:
                print(f"[fit] chunk {c + 1}/{len(chunks)}")
    else:
        workers = None if n_jobs in (-1, None) else n_jobs
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = []
            for c, r in enumerate(ex.map(_fit_chunk, chunks)):
                results.append(r)
                if verbose:
                    print(f"[fit] chunk {c + 1}/{len(chunks)}")

    res = np.concatenate(results, axis=0)
    shape = (n_T, ny, nx)
    names = ["rel_time", "p", "B", "A", "msr"]
    maps = {nm: res[:, k].reshape(shape) for nm, k in zip(names, range(5))}
    with np.errstate(invalid="ignore"):
        maps["rel_time_int"] = maps["rel_time"] * gamma(1.0 / maps["p"] + 1.0)
    return maps


# --------------------------------------------------------------------------
# Step 3: plots
# --------------------------------------------------------------------------
def _colors(n, cmap):
    cm = plt.get_cmap(cmap)
    return [cm(x) for x in (np.linspace(0, 1, n) if n > 1 else [0.5])]


def _panel_grid(title, tau, xlim_lin_max, ylim_log_min):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex="col")
    for r, ylog in enumerate((False, True)):
        for c, xlog in enumerate((False, True)):
            ax = axs[r, c]
            if xlog:
                ax.set_xscale("log")
                ax.set_xlim(tau.min() * 0.8, tau.max() * 1.2)
            else:
                ax.set_xlim(0, xlim_lin_max)
            if ylog:
                ax.set_yscale("log")
                ax.set_ylim(ylim_log_min, 1.3)
            ax.set_xlabel(r"$\tau$ (s)")
            ax.set_ylabel("correlation")
            ax.grid(alpha=0.3)
    fig.suptitle(title)
    return fig, axs


def _draw(axs, tau, tau_fine, y, params, color, label=None):
    for ax in axs.ravel():
        ax.plot(tau, y, "o", ms=3, color=color, alpha=0.8)
        if np.isfinite(params[0]):
            ax.plot(tau_fine, stretched_exp(tau_fine, *params), "-",
                    color=color, lw=1.2, label=label)


def make_diagnostic_plots(cmap4d, tau, T, maps, plot_dir, prefix,
                          plot_frames=(0,), plot_metapixels=((0, 0),),
                          Z=4, cmap="viridis", ylim_log_min=0.01, X=3.0,
                          show=False, dpi=130):
    """
    (1) one figure per coarse time index in plot_frames, curves for
        metapixels on a grid with stride Z.
    (2) one figure per (k, l) in plot_metapixels, curves for all coarse times.
    Each figure: 2x2 panels (rows: lin/log y; columns: lin/log x).
    """
    os.makedirs(plot_dir, exist_ok=True)
    tau = np.asarray(tau, float)
    tau_fine = np.logspace(np.log10(tau.min()), np.log10(tau.max()), 300)
    n_tau, n_T, ny, nx = cmap4d.shape
    saved = []

    def params_at(j, k, l):
        return (maps["rel_time"][j, k, l], maps["p"][j, k, l],
                maps["B"][j, k, l], maps["A"][j, k, l])

    # ---- (1) frames --------------------------------------------------------
    for j in plot_frames:
        pix = [(k, l) for k in range(0, ny, Z) for l in range(0, nx, Z)]
        mean_rt = np.nanmean(maps["rel_time"][j])
        xmax = X * mean_rt if np.isfinite(mean_rt) else tau.max()
        fig, axs = _panel_grid(
            f"T[{j}] = {T[j]:.4g} s  (metapixels every {Z})", tau, xmax,
            ylim_log_min)
        cols = _colors(len(pix), cmap)
        for (k, l), col in zip(pix, cols):
            _draw(axs, tau, tau_fine, cmap4d[:, j, k, l], params_at(j, k, l), col)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, len(pix) - 1))
        fig.colorbar(sm, ax=axs, label="metapixel index (row-major)")
        path = os.path.join(plot_dir, f"{prefix}_frame{j}.png")
        fig.savefig(path, dpi=dpi)
        saved.append(path)
        plt.show() if show else plt.close(fig)

    # ---- (2) metapixels ----------------------------------------------------
    for (k, l) in plot_metapixels:
        mean_rt = np.nanmean(maps["rel_time"][:, k, l])
        xmax = X * mean_rt if np.isfinite(mean_rt) else tau.max()
        fig, axs = _panel_grid(f"metapixel [{k}, {l}], all times", tau, xmax,
                               ylim_log_min)
        cols = _colors(n_T, cmap)
        for j, col in enumerate(cols):
            _draw(axs, tau, tau_fine, cmap4d[:, j, k, l], params_at(j, k, l), col)
        sm = plt.cm.ScalarMappable(cmap=cmap,
                                   norm=plt.Normalize(np.min(T), np.max(T)))
        fig.colorbar(sm, ax=axs, label="T (s)")
        path = os.path.join(plot_dir, f"{prefix}_pixel_{k}_{l}.png")
        fig.savefig(path, dpi=dpi)
        saved.append(path)
        plt.show() if show else plt.close(fig)
    return saved


# --------------------------------------------------------------------------
# Main function
# --------------------------------------------------------------------------
def correlation_decay_analysis(
        cmap_list, t, tau, frame_range, out_dir, prefix="cmap",
        N=4, M=50,
        # fit options
        fit_A=False, fit_B=False, A_init=1.0, B_init=0.0, p_init=1.0,
        A_bounds=(0.95, 1.05), B_bounds=(-0.05, 0.25),
        p_bounds=(0.8, 2.0), rel_time_bounds=(0.01, 10.0),
        n_jobs=1, chunk_size=2000,
        # memory
        max_ram_gb=16.0, recompute_coarse_graining=True,
        # plots
        make_plots=True, plot_frames=(0,), plot_metapixels=((0, 0),),
        Z=4, ylim_log_min=0.01, X=3.0, cmap="viridis", show_plots=False,
        verbose=True):
    """
    Parameters
    ----------
    cmap_list : list of image sequences; cmap_list[i].GetImage(j) -> 2D array
                (correlation between t[j] and t[j] + tau[i]).
    t, tau    : 1D arrays (seconds): frame times and time delays.
                tau must be sorted in increasing order (and > 0 for log axes).
    frame_range : (first_frame, stop_frame), stop excluded, in frame units.
    out_dir, prefix : output location / file prefix.
    N, M      : spatial binning (NxN pixels) and temporal binning (M frames).
    fit_A, fit_B : let A / B vary (bounded) instead of fixing them to
                A_init (=1) / B_init (=0).
    *_bounds  : bounds for A, B, p, rel_time (seconds).
    n_jobs    : processes for fitting (1 = serial, -1 = all cores).
    max_ram_gb : raise if the 4D array exceeds this size.
    recompute_coarse_graining : if False and the .raw already exists, reuse it.
    plot_frames : indices of coarse-grained times (0 .. n_T-1) for plot (1).
    plot_metapixels : list of (k, l) metapixel indices for plot (2).
    Z         : stride (in metapixels) for plot (1).
    ylim_log_min : lower y limit on log-y panels.
    X         : linear-x upper limit = X * mean rel_time.

    Returns
    -------
    dict with 'cmap4d', 'T', 'maps' (rel_time, p, B, A, msr, rel_time_int),
    'paths' (raw files) and 'plots'.
    """
    t = np.asarray(t, float)
    tau = np.asarray(tau, float)
    if len(tau) != len(cmap_list):
        raise ValueError("len(tau) must equal len(cmap_list)")
    if np.any(np.diff(tau) <= 0):
        raise ValueError("tau must be strictly increasing")
    f0, f1 = frame_range
    os.makedirs(out_dir, exist_ok=True)
    cg_path = os.path.join(out_dir, f"{prefix}_cg.raw")
    meta_path = os.path.join(out_dir, f"{prefix}_meta.json")

    # ---- 1. coarse-graining -----------------------------------------------
    n_T = (f1 - f0) // M
    if os.path.exists(cg_path) and not recompute_coarse_graining:
        with open(meta_path) as fh:
            meta = json.load(fh)
        n_T, ny, nx = meta["n_T"], meta["ny"], meta["nx"]
        if verbose:
            print("Reusing existing coarse-grained file")
    else:
        n_T, ny, nx, _ = coarse_grain_to_raw(cmap_list, f0, f1, N, M,
                                             cg_path, verbose)
    # reference times: mean of t over each frame bin
    T = np.array([t[f0 + b * M: f0 + (b + 1) * M].mean() for b in range(n_T)])

    with open(meta_path, "w") as fh:
        json.dump({"dtype": "float32", "order": "C",
                   "cg_shape": [len(tau), n_T, ny, nx],
                   "maps_shape": [n_T, ny, nx],
                   "n_T": n_T, "ny": ny, "nx": nx, "N": N, "M": M,
                   "frame_range": [f0, f1], "tau": tau.tolist(),
                   "T": T.tolist(), "fit_A": fit_A, "fit_B": fit_B}, fh,
                  indent=1)

    # ---- 2. load in RAM (size check) --------------------------------------
    shape4d = (len(tau), n_T, ny, nx)
    size_gb = np.prod(shape4d, dtype=np.float64) * 4 / 1024 ** 3
    if verbose:
        print(f"4D array {shape4d}: {size_gb:.2f} GB")
    if size_gb > max_ram_gb:
        raise MemoryError(f"4D array is {size_gb:.1f} GB > limit {max_ram_gb} GB; "
                          "increase N or M, or reduce frame_range")
    cmap4d = np.fromfile(cg_path, dtype=np.float32).reshape(shape4d)

    # ---- 3. fits ------------------------------------------------------------
    maps = fit_stretched_exponential(
        cmap4d, tau, fit_A=fit_A, fit_B=fit_B, A_init=A_init, B_init=B_init,
        p_init=p_init, A_bounds=A_bounds, B_bounds=B_bounds,
        p_bounds=p_bounds, rel_time_bounds=rel_time_bounds,
        n_jobs=n_jobs, chunk_size=chunk_size, verbose=verbose)

    paths = {"cg": cg_path}
    for name, arr in maps.items():
        p_ = os.path.join(out_dir, f"{prefix}_{name}.raw")
        arr.astype(np.float32).tofile(p_)
        paths[name] = p_

    # ---- 4. plots -----------------------------------------------------------
    plots = []
    if make_plots:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plots = make_diagnostic_plots(
                cmap4d, tau, T, maps, os.path.join(out_dir, "plots"), prefix,
                plot_frames=plot_frames, plot_metapixels=plot_metapixels,
                Z=Z, cmap=cmap, ylim_log_min=ylim_log_min, X=X,
                show=show_plots)

    return {"cmap4d": cmap4d, "T": T, "maps": maps, "paths": paths,
            "plots": plots}
