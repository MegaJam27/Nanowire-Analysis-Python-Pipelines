#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Raman Spectrum Viewer — RamanSPy + Voigt fitting edition
- Load per-spectrum CSVs (columns: wavenumber,intensity[,x,y])
- Filter by Raman shift range
- Browse and overlay spectra
- Preprocess via RamanSPy (if available) or built-in pipeline
- Peak detection (SciPy find_peaks)
- Optional Voigt peak fitting (lmfit) for sub-pixel centers
- Export peaks (focused spectrum) and batch export across files
"""

from __future__ import annotations
import io
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

# Optional sklearn for isotonic baseline (built-in fallback)
try:
    from sklearn.isotonic import IsotonicRegression
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

# Optional RamanSPy for preprocessing
try:
    import ramanspy as rsp
    _HAS_RSP = True
except Exception:
    _HAS_RSP = False

# Optional lmfit for Voigt peak fitting
try:
    from lmfit.models import VoigtModel, ConstantModel
    _HAS_LMFIT = True
except Exception:
    _HAS_LMFIT = False

import plotly.graph_objects as go
import streamlit as st


# -------------------------- IO helpers --------------------------

def read_csv_auto(path: Path) -> pd.DataFrame:
    """
    Load a CSV with at least wavenumber & intensity columns.
    Tries comma, semicolon, tab; keeps x,y columns if present.
    """
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
        except Exception:
            continue
        cols = {c.strip().lower(): c for c in df.columns}
        if "wavenumber" in cols and "intensity" in cols:
            df[cols["wavenumber"]] = pd.to_numeric(df[cols["wavenumber"]], errors="coerce")
            df[cols["intensity"]] = pd.to_numeric(df[cols["intensity"]], errors="coerce")
            df = df.dropna(subset=[cols["wavenumber"], cols["intensity"]])
            df = df.rename(columns={cols["wavenumber"]: "wavenumber", cols["intensity"]: "intensity"})
            for k in ("x", "y"):
                if k in cols:
                    df = df.rename(columns={cols[k]: k})
                    df[k] = pd.to_numeric(df[k], errors="coerce")
            return df
    raise ValueError(
        f"Could not read required columns in {path.name}. "
        f"Expected at least 'wavenumber,intensity'."
    )


def list_csvs(folder: Path) -> List[Path]:
    return sorted([p for p in folder.glob("*.csv") if p.is_file()])


def to_csv_bytes(df: pd.DataFrame, sep: str = ",") -> bytes:
    bio = io.StringIO()
    df.to_csv(bio, index=False, sep=sep)
    return bio.getvalue().encode("utf-8-sig")  # Excel-friendly


# -------------------------- Built-in processing --------------------------

def apply_range(df: pd.DataFrame, rmin: Optional[float], rmax: Optional[float]) -> pd.DataFrame:
    mm = pd.Series(True, index=df.index)
    if rmin is not None:
        mm &= df["wavenumber"] >= rmin
    if rmax is not None:
        mm &= df["wavenumber"] <= rmax
    return df.loc[mm]


def baseline_als(y: np.ndarray, lam: float = 1e5, p: float = 0.01, n_iter: int = 10) -> np.ndarray:
    """
    Asymmetric least squares baseline (your original ALS).
    """
    L = len(y)
    D = np.diff(np.eye(L), 2)
    w = np.ones(L)
    for _ in range(n_iter):
        W = np.diag(w)
        Z = W + lam * D.T @ D
        z = np.linalg.solve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def baseline_isotonic(y: np.ndarray) -> np.ndarray:
    """
    Isotonic baseline (or simple cumulative-min fallback).
    """
    if not _HAS_SKLEARN:
        return np.minimum.accumulate(y)
    x = np.arange(len(y))
    ir = IsotonicRegression(increasing=True)
    y_low = np.minimum.accumulate(y)
    return ir.fit_transform(x, y_low)


def preprocess_builtin(y: np.ndarray,
                       do_baseline: bool,
                       baseline_method: str,
                       smooth_window: int,
                       smooth_poly: int,
                       normalize: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Your original preprocessing path: baseline + SavGol + normalization.
    Returns: (processed, baseline)
    """
    yb = np.zeros_like(y)
    ys = y.copy()

    if do_baseline:
        if baseline_method.startswith("ALS"):
            yb = baseline_als(ys, lam=1e5, p=0.01, n_iter=10)
        else:
            yb = baseline_isotonic(ys)
        ys = ys - yb

    if smooth_window >= 5 and smooth_window % 2 == 1 and smooth_poly < smooth_window:
        ys = savgol_filter(ys, int(smooth_window), int(smooth_poly), mode="interp")

    if normalize == "Max = 1":
        maxv = np.max(ys) if np.max(ys) != 0 else 1.0
        ys = ys / maxv
    elif normalize == "Area = 1":
        area = np.trapz(ys) if np.trapz(ys) != 0 else 1.0
        ys = ys / area

    return ys, yb


# -------------------------- RamanSPy-based preprocessing --------------------------

def rsp_build_pipeline(rmin: Optional[float],
                       rmax: Optional[float],
                       do_baseline: bool,
                       smooth_window: int,
                       smooth_poly: int,
                       normalize: str):
    """
    Build a RamanSPy preprocessing pipeline mirroring your sidebar settings.
    Uses:
      - Cropper(rmin, rmax)
      - SavGol denoise
      - ASLS baseline (if enabled)
      - Max or Area normalisation
    """
    steps = []

    if rmin is not None and rmax is not None:
        steps.append(
            rsp.preprocessing.misc.Cropper(region=(float(rmin), float(rmax)))
        )

    # Denoise (Savitzky–Golay)
    if smooth_window >= 5 and smooth_window % 2 == 1:
        steps.append(
            rsp.preprocessing.denoise.SavGol(
                window_length=int(smooth_window),
                polyorder=int(smooth_poly)
            )
        )

    # Baseline
    if do_baseline:
        # ASLS is a solid general choice
        steps.append(
            rsp.preprocessing.baseline.ASLS()
        )

    # Normalisation
    if normalize == "Max = 1":
        steps.append(rsp.preprocessing.normalise.MaxIntensity(pixelwise=False))
    elif normalize == "Area = 1":
        steps.append(rsp.preprocessing.normalise.AUC(pixelwise=False))

    return rsp.preprocessing.Pipeline(steps)


def preprocess_ramanSpy(x: np.ndarray,
                        y: np.ndarray,
                        rmin: Optional[float],
                        rmax: Optional[float],
                        do_baseline: bool,
                        smooth_window: int,
                        smooth_poly: int,
                        normalize: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess a single spectrum using RamanSPy.
    Returns (x_processed, y_processed).
    Baseline is *already removed* inside the pipeline if baseline step is present.
    """
    spec = rsp.Spectrum(y, x)
    pipe = rsp_build_pipeline(rmin, rmax, do_baseline, smooth_window, smooth_poly, normalize)
    spec_p = pipe.apply(spec)
    x_p = np.asarray(spec_p.spectral_axis)
    y_p = np.asarray(spec_p.spectral_data)
    return x_p, y_p


# -------------------------- Peak detection --------------------------

def detect_peaks(x: np.ndarray, y: np.ndarray,
                 prominence: float,
                 width: float,
                 height: Optional[float],
                 distance: Optional[int],
                 top_n: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    SciPy find_peaks-based detector, with Top N limiting.
    """
    kwargs = {}
    if prominence and prominence > 0:
        kwargs["prominence"] = prominence
    if width and width > 0:
        kwargs["width"] = width
    if height and height > 0:
        kwargs["height"] = height
    if distance and distance > 0:
        kwargs["distance"] = distance
    idx, props = find_peaks(y, **kwargs)

    # Limit by Top N (by intensity) if requested
    if idx.size and top_n and top_n > 0:
        order = np.argsort(y[idx])[::-1]
        idx = idx[order][:top_n]
        for k, v in list(props.items()):
            if isinstance(v, np.ndarray) and v.shape[0] == order.shape[0]:
                props[k] = v[order][:top_n]

    return np.sort(idx), props


# -------------------------- Voigt peak fitting (lmfit) --------------------------

def fit_one_peak(x: np.ndarray,
                 y: np.ndarray,
                 peak_idx: int,
                 half_window_pts: int,
                 model: str = "Voigt") -> Optional[dict]:
    """
    Fit a Voigt + constant baseline to one peak using lmfit.
    Returns dict with center, fwhm, amplitude, offset, r2, y_at_center, window_pts.
    If lmfit is not installed or fit fails, returns None.
    """
    if not _HAS_LMFIT:
        return None

    i0 = int(peak_idx)
    i1 = max(0, i0 - half_window_pts)
    i2 = min(len(x) - 1, i0 + half_window_pts)
    xw = x[i1:i2 + 1]
    yw = y[i1:i2 + 1]
    if xw.size < 7:
        return None  # too few points to fit robustly

    try:
        # Voigt + constant baseline
        vmod = VoigtModel(prefix="v_")
        cmod = ConstantModel(prefix="c_")
        mod = vmod + cmod

        # Initial guesses
        x0 = float(x[i0])
        A0 = float((yw.max() - yw.min()) * np.sqrt(2 * np.pi))
        sig0 = max((xw[-1] - xw[0]) / 20.0, 0.2)
        gam0 = sig0

        params = mod.make_params(
            v_center=x0,
            v_sigma=sig0,
            v_gamma=gam0,
            v_amplitude=A0,
            c_c=float(yw.min()),
        )
        params["v_center"].min = float(xw.min())
        params["v_center"].max = float(xw.max())
        params["v_sigma"].min = 1e-4
        params["v_gamma"].min = 1e-4

        out = mod.fit(yw, params, x=xw, nan_policy="omit", max_nfev=2000)
        cen = out.params["v_center"].value
        sig = abs(out.params["v_sigma"].value)
        gam = abs(out.params["v_gamma"].value)
        amp = out.params["v_amplitude"].value
        off = out.params["c_c"].value

        yfit = out.best_fit
        ss_res = float(np.sum((yw - yfit) ** 2))
        ss_tot = float(np.sum((yw - np.mean(yw)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot

        # Voigt FWHM approximation
        fwhm = 0.5346 * (2 * gam) + np.sqrt(0.2166 * (2 * gam) ** 2 + (2.35482 * sig) ** 2)

        # Intensity at fitted center
        x0_arr = np.array([cen])
        y0 = mod.eval(out.params, x=x0_arr)[0]

        return {
            "center": float(cen),
            "fwhm": float(fwhm),
            "amplitude": float(amp),
            "offset": float(off),
            "r2": float(r2),
            "y_at_center": float(y0),
            "window_pts": int(xw.size),
        }
    except Exception:
        return None


def fit_peaks_over_indices(x: np.ndarray,
                           y: np.ndarray,
                           peak_indices: np.ndarray,
                           half_window_pts: int,
                           model: str = "Voigt") -> List[Optional[dict]]:
    """
    Fit Voigt to all peaks; model argument kept for compatibility.
    """
    results = []
    for idx in peak_indices:
        results.append(fit_one_peak(x, y, int(idx), half_window_pts, model))
    return results


# -------------------------- Streamlit UI --------------------------

st.set_page_config(page_title="Raman Viewer", layout="wide")
st.title("Raman Spectrum Viewer")

# Sidebar: folder + options
st.sidebar.header("Data Source")
folder_str = st.sidebar.text_input("Folder with CSV files", value="")
folder = Path(folder_str).expanduser() if folder_str else None

if not folder or not folder.exists():
    st.info("Enter a valid folder path in the sidebar to load spectra.")
    st.stop()

csv_paths = list_csvs(folder)
if not csv_paths:
    st.warning("No CSV files found in that folder.")
    st.stop()

# Determine defaults from first file
try:
    df0 = read_csv_auto(csv_paths[0])
    x_min, x_max = float(df0["wavenumber"].min()), float(df0["wavenumber"].max())
except Exception as e:
    st.error(f"Failed to read first CSV: {e}")
    st.stop()

st.sidebar.header("Raman Shift Range")
rmin = st.sidebar.number_input("Min (cm⁻¹)", value=x_min)
rmax = st.sidebar.number_input("Max (cm⁻¹)", value=x_max)

st.sidebar.header("Preprocessing")

if _HAS_RSP:
    use_rsp = st.sidebar.checkbox("Use RamanSPy preprocessing", value=True)
    st.sidebar.caption("RamanSPy pipeline: crop → SavGol → ASLS (opt.) → normalisation.")
else:
    use_rsp = False
    st.sidebar.caption("RamanSPy not installed. Using built-in preprocessing only.\n"
                       "Install with: pip install ramanspy")

do_baseline = st.sidebar.checkbox("Baseline correction", value=False)
baseline_method = st.sidebar.selectbox(
    "Baseline method (built-in only)",
    ["ALS (fast)", "Isotonic" + ("" if _HAS_SKLEARN else " (fallback)")],
    index=0,
    disabled=(not do_baseline or use_rsp)  # RamanSPy has its own ASLS
)
smooth_window = st.sidebar.number_input("Savitzky–Golay window (odd ≥5)", min_value=1, step=2, value=7)
smooth_poly = st.sidebar.number_input("Savitzky–Golay polyorder (< window)", min_value=1, step=1, value=3)
normalize = st.sidebar.selectbox("Normalize", ["None", "Max = 1", "Area = 1"], index=0)

st.sidebar.header("Peak Detection")
prom = st.sidebar.number_input("Prominence", min_value=0.0, value=0.0)
width = st.sidebar.number_input("Width (samples)", min_value=0.0, value=0.0)
height = st.sidebar.number_input("Height (min y)", value=0.0)
distance = st.sidebar.number_input("Min distance (samples)", min_value=0, value=0)
top_n = st.sidebar.number_input("Top N peaks to list", min_value=0, value=10)

st.sidebar.header("Peak Fitting (optional)")
if _HAS_LMFIT:
    do_fit = st.sidebar.checkbox("Fit peaks (Voigt) for true centers", value=False)
    fit_half_window = st.sidebar.number_input(
        "Half window (points on each side)", min_value=3, value=8,
        help="Fit window = 2*half + 1 points"
    )
    fit_model = "Voigt"
else:
    do_fit = False
    fit_half_window = st.sidebar.number_input(
        "Half window (points on each side)", min_value=3, value=8,
        help="Install lmfit to enable Voigt fitting", disabled=True
    )
    fit_model = "None"
    st.sidebar.caption("lmfit not installed. Peak fitting disabled.\n"
                       "Install with: pip install lmfit")

st.sidebar.header("Compare / Export")
sep = st.sidebar.selectbox("CSV delimiter for export", [",", ";", "\t"], index=0)

# Main controls
left, right = st.columns([2, 1])
with left:
    st.subheader("Selection & Navigation")
    all_names = [p.name for p in csv_paths]
    multi = st.multiselect("Select spectra to compare (overlay)", options=all_names, default=all_names[:1])
    current = st.selectbox("Focus spectrum", options=all_names, index=0)
    c_idx = all_names.index(current)
    colA, colB, colC = st.columns(3)
    with colA:
        if st.button("⬅ Prev"):
            c_idx = max(0, c_idx - 1)
    with colB:
        if st.button("Next ➡"):
            c_idx = min(len(all_names) - 1, c_idx + 1)
    current = all_names[c_idx]

with right:
    st.subheader("Quick Info")
    st.markdown(f"**Folder:** `{folder}`")
    st.markdown(f"**Files found:** {len(csv_paths)}")
    st.markdown(f"**Range filter:** {rmin:.2f} – {rmax:.2f} cm⁻¹")
    proc_txt = (
        ("RamanSPy" if (use_rsp and _HAS_RSP) else "Built-in") +
        f"; SavGol(win={smooth_window}, poly={smooth_poly}), Norm={normalize}" +
        (", baseline on" if do_baseline else ", baseline off")
    )
    st.markdown(f"**Processing:** {proc_txt}")
    fit_txt = "On" if (do_fit and _HAS_LMFIT) else "Off"
    if do_fit and _HAS_LMFIT:
        st.markdown(f"**Fitting:** {fit_txt} [Voigt, ±{fit_half_window} pts]")
    else:
        st.markdown(f"**Fitting:** {fit_txt}")

# Tabs
plot_tab, peaks_tab, batch_tab = st.tabs(["📈 Plot", "📌 Peaks", "📦 Batch export"])

# Visual smoothing for lines
_visual_smooth = 1.3

# -------------------------- Plot overlays --------------------------
with plot_tab:
    fig = go.Figure()
    for name in multi:
        path = folder / name
        try:
            df = read_csv_auto(path).sort_values("wavenumber")
            x_full = df["wavenumber"].to_numpy()
            y_full = df["intensity"].to_numpy()

            if use_rsp and _HAS_RSP:
                x_proc, y_proc = preprocess_ramanSpy(
                    x_full, y_full,
                    rmin, rmax,
                    do_baseline,
                    int(smooth_window), int(smooth_poly),
                    normalize
                )
            else:
                df_r = apply_range(df, rmin, rmax)
                x_proc = df_r["wavenumber"].to_numpy()
                y_raw = df_r["intensity"].to_numpy()
                y_proc, _ = preprocess_builtin(
                    y_raw,
                    do_baseline,
                    baseline_method,
                    int(smooth_window),
                    int(smooth_poly),
                    normalize
                )

            fig.add_trace(go.Scatter(
                x=x_proc,
                y=y_proc,
                mode="lines",
                name=name,
                line=dict(shape="spline", smoothing=_visual_smooth, width=1.2)
            ))
        except Exception as e:
            st.warning(f"Skipping {name}: {e}")
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title="Intensity (a.u.)",
        legend_title="Spectra",
        hovermode="x unified",
        height=600
    )
    st.plotly_chart(fig, use_container_width=True)


# -------------------------- Peaks for focused spectrum --------------------------

def build_peaks_table(x_proc: np.ndarray, y_proc: np.ndarray) -> pd.DataFrame:
    idx, props = detect_peaks(x_proc, y_proc, prom, width, height, distance, int(top_n))
    if idx.size == 0:
        return pd.DataFrame(columns=[
            "wavenumber", "intensity", "prominence", "width",
            "fit_center", "fit_fwhm", "fit_amp", "fit_offset", "fit_r2", "fit_model"
        ])

    # base table from discrete maxima
    pk_df = pd.DataFrame({
        "wavenumber": x_proc[idx],
        "intensity": y_proc[idx],
        "prominence": props.get("prominences", np.full(idx.size, np.nan)),
        "width": props.get("widths", np.full(idx.size, np.nan)),
    })

    if not do_fit or not _HAS_LMFIT:
        pk_df = pk_df.sort_values("wavenumber").reset_index(drop=True)
        pk_df[["fit_center", "fit_fwhm", "fit_amp", "fit_offset", "fit_r2", "fit_model"]] = np.nan
        return pk_df

    # Voigt fit each detected peak
    fit_results = fit_peaks_over_indices(x_proc, y_proc, idx, int(fit_half_window))
    centers, fwhms, amps, offs, r2s, models = [], [], [], [], [], []
    intens_at_center = []
    for i, res in enumerate(fit_results):
        if res is None:
            centers.append(np.nan)
            fwhms.append(np.nan)
            amps.append(np.nan)
            offs.append(np.nan)
            r2s.append(np.nan)
            models.append(np.nan)
            intens_at_center.append(pk_df.iloc[i]["intensity"])
        else:
            centers.append(res["center"])
            fwhms.append(res["fwhm"])
            amps.append(res["amplitude"])
            offs.append(res["offset"])
            r2s.append(res["r2"])
            models.append("Voigt")
            intens_at_center.append(res["y_at_center"])

    pk_df["fit_center"] = centers
    pk_df["fit_fwhm"] = fwhms
    pk_df["fit_amp"] = amps
    pk_df["fit_offset"] = offs
    pk_df["fit_r2"] = r2s
    pk_df["fit_model"] = models

    # Prefer fitted centers where available
    pk_df["wavenumber"] = np.where(~np.isnan(pk_df["fit_center"]), pk_df["fit_center"], pk_df["wavenumber"])
    pk_df["intensity"] = intens_at_center

    pk_df = pk_df.sort_values("wavenumber").reset_index(drop=True)
    return pk_df


with peaks_tab:
    focus_path = folder / current
    try:
        df = read_csv_auto(focus_path).sort_values("wavenumber")
        x_full = df["wavenumber"].to_numpy()
        y_full = df["intensity"].to_numpy()

        if use_rsp and _HAS_RSP:
            x_proc, y_proc = preprocess_ramanSpy(
                x_full, y_full,
                rmin, rmax,
                do_baseline,
                int(smooth_window), int(smooth_poly),
                normalize
            )
            # We don't have a separate baseline curve from RamanSPy pipeline
            y_base = None
        else:
            df_r = apply_range(df, rmin, rmax)
            x_proc = df_r["wavenumber"].to_numpy()
            y_raw = df_r["intensity"].to_numpy()
            y_proc, y_base = preprocess_builtin(
                y_raw,
                do_baseline,
                baseline_method,
                int(smooth_window),
                int(smooth_poly),
                normalize
            )

        pk_df = build_peaks_table(x_proc, y_proc)

        # Visual
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=x_proc,
            y=y_proc,
            mode="lines",
            name="Processed",
            line=dict(shape="spline", smoothing=_visual_smooth, width=1.2)
        ))
        if do_baseline and (y_base is not None):
            fig2.add_trace(go.Scatter(
                x=x_proc,
                y=y_base,
                mode="lines",
                name="Baseline (built-in)",
                line=dict(shape="spline", smoothing=_visual_smooth, width=1.0, dash="dot")
            ))

        if not pk_df.empty:
            fig2.add_trace(go.Scatter(
                x=pk_df["wavenumber"], y=pk_df["intensity"],
                mode="markers",
                name=("Fitted peaks" if (do_fit and _HAS_LMFIT) else "Peaks"),
                marker={"size": 9, "symbol": "diamond"}
            ))
        fig2.update_layout(
            template="plotly_white",
            xaxis_title="Raman shift (cm⁻¹)",
            yaxis_title="Intensity (a.u.)",
            hovermode="x unified",
            height=500
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown(
            f"**Focused file:** `{current}`  —  "
            f"{('Voigt-fitted centers' if (do_fit and _HAS_LMFIT) else 'Detected peaks')} below"
        )
        st.dataframe(pk_df, use_container_width=True)

        if not pk_df.empty:
            st.download_button(
                "Download peak table (CSV)",
                data=to_csv_bytes(pk_df, sep=sep),
                file_name=f"{Path(current).stem}_peaks.csv",
                mime="text/csv",
            )
    except Exception as e:
        st.error(f"Failed to analyze `{current}`: {e}")


# -------------------------- Batch export peaks --------------------------

with batch_tab:
    st.subheader("Batch export peaks")
    scope = st.radio("Scope", ["All files in folder", "Only selected (overlay)"], horizontal=True)
    run_btn = st.button("Compute peaks and prepare CSV")

    if run_btn:
        combined_rows = []
        names_to_process = all_names if scope == "All files in folder" else list(multi)
        failures = []

        for name in names_to_process:
            path = folder / name
            try:
                df = read_csv_auto(path).sort_values("wavenumber")
                x_full = df["wavenumber"].to_numpy()
                y_full = df["intensity"].to_numpy()

                if use_rsp and _HAS_RSP:
                    x_proc, y_proc = preprocess_ramanSpy(
                        x_full, y_full,
                        rmin, rmax,
                        do_baseline,
                        int(smooth_window), int(smooth_poly),
                        normalize
                    )
                else:
                    df_r = apply_range(df, rmin, rmax)
                    if df_r.empty:
                        continue
                    x_proc = df_r["wavenumber"].to_numpy()
                    y_raw = df_r["intensity"].to_numpy()
                    y_proc, _ = preprocess_builtin(
                        y_raw,
                        do_baseline,
                        baseline_method,
                        int(smooth_window),
                        int(smooth_poly),
                        normalize
                    )

                idx, props = detect_peaks(x_proc, y_proc, prom, width, height, distance, int(top_n))
                if idx.size == 0:
                    continue

                if do_fit and _HAS_LMFIT:
                    fit_results = fit_peaks_over_indices(x_proc, y_proc, idx, int(fit_half_window))
                else:
                    fit_results = [None] * len(idx)

                rows = []
                for i, pi in enumerate(idx):
                    wn = float(x_proc[pi])
                    inten = float(y_proc[pi])

                    prom_i = float(props.get("prominences", np.array([np.nan] * len(idx)))[i]) if "prominences" in props else np.nan
                    width_i = float(props.get("widths", np.array([np.nan] * len(idx)))[i]) if "widths" in props else np.nan

                    fr = fit_results[i]
                    if fr is not None:
                        wn = fr["center"]
                        inten = fr["y_at_center"]

                    xi = df["x"].dropna().iloc[0] if "x" in df.columns and df["x"].notna().any() else np.nan
                    yi = df["y"].dropna().iloc[0] if "y" in df.columns and df["y"].notna().any() else np.nan

                    rows.append({
                        "file": name,
                        "wavenumber": wn,
                        "intensity": inten,
                        "prominence": prom_i,
                        "width": width_i,
                        "fit_center": (fr["center"] if fr is not None else np.nan),
                        "fit_fwhm": (fr["fwhm"] if fr is not None else np.nan),
                        "fit_amp": (fr["amplitude"] if fr is not None else np.nan),
                        "fit_offset": (fr["offset"] if fr is not None else np.nan),
                        "fit_r2": (fr["r2"] if fr is not None else np.nan),
                        "fit_model": ("Voigt" if fr is not None else np.nan),
                        "x": float(xi) if not pd.isna(xi) else np.nan,
                        "y": float(yi) if not pd.isna(yi) else np.nan,
                        "rmin": float(rmin) if rmin is not None else np.nan,
                        "rmax": float(rmax) if rmax is not None else np.nan,
                        "prominence_thr": float(prom) if prom is not None else np.nan,
                    })

                combined_rows.append(pd.DataFrame(rows))

            except Exception as e:
                failures.append(f"{name}: {e}")

        if combined_rows:
            combined = pd.concat(combined_rows, ignore_index=True)
            st.success(f"Prepared peaks from {len(combined['file'].unique())} file(s).")
            st.dataframe(combined, use_container_width=True, height=420)
            st.download_button(
                "Download ALL peaks (CSV)",
                data=to_csv_bytes(combined, sep=sep),
                file_name="all_peaks.csv",
                mime="text/csv",
            )
        else:
            st.info("No peaks found with the current settings.")

        if failures:
            with st.expander("Show files that could not be processed"):
                for msg in failures:
                    st.write("• " + msg)

# Footer
st.caption(
    "Backend: RamanSPy (if installed) for preprocessing + SciPy peak detection, "
    "optional Voigt fitting with lmfit for sub-pixel centers. "
    "Tune prominence, range and smoothing to control what counts as a peak."
)
