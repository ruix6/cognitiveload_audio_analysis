#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot ERP/TRF comparison (Low- vs High-Cognitive Load) at Cz
Compatible with Python ≥3.7
"""

from __future__ import annotations   # Delay annotation parsing (optional, but safe)
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import ttest_rel
from mne.stats import fdr_correction
from typing import Union, Tuple, Optional

try:
    import eelbrain           # Needed only for topographic plots
except ImportError:
    eelbrain = None

# ---------- Unified Matplotlib Style ----------
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'axes.linewidth': 1.2,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10
})

# ------------------------------------------------------------------
# Data Loading
# ------------------------------------------------------------------
def load_group_trf(
    band: str = 'fullband',
    result_dir: Union[str, Path] = 'results',
    return_ndvar: bool = False
):
    """
    Load <result_dir>/<band>/auditory_trf_<band>.npy and calculation_trf_<band>.npy

    Return ndarray(shape = [subjects, times, channels])
    If return_ndvar=True and eelbrain is installed, return NDVar
    """
    root = Path(result_dir) / band
    aud_np = np.load(root / f'auditory_trf_{band}.npy', allow_pickle=True)
    cal_np = np.load(root / f'calculation_trf_{band}.npy', allow_pickle=True)

    if return_ndvar and eelbrain is not None:
        aud_nd = eelbrain.NDVar(aud_np, dims=('subject', 'time', 'space'))
        cal_nd = eelbrain.NDVar(cal_np, dims=('subject', 'time', 'space'))
        return aud_nd, cal_nd

    return aud_np, cal_np


# ------------------------------------------------------------------
# ERP/TRF Plotting
# ------------------------------------------------------------------
def plot_erp_2cons_results_v2(
    erp1: np.ndarray,
    erp2: np.ndarray,
    times: np.ndarray,
    labels: Tuple[str, str] = ('Low', 'High'),
    ylim: Optional[Tuple[float, float]] = None,
    fdr_alpha: float = 0.05,
    save_path: Optional[Union[str, Path]] = None
):
    """
    Plot Cz ERP + paired t-test + FDR significant intervals, and let
    · Time scale at y=0
    · Amplitude scale at x=0
    """
    erp1, erp2 = np.asarray(erp1), np.asarray(erp2)
    n_sub, n_t = erp1.shape
    if erp2.shape != (n_sub, n_t):
        raise ValueError('Dimensions of erp1 and erp2 do not match!')

    # ---------------- Group Mean & SEM ----------------
    mean1, mean2 = erp1.mean(0), erp2.mean(0)
    sem1 = erp1.std(0, ddof=1) / np.sqrt(n_sub)
    sem2 = erp2.std(0, ddof=1) / np.sqrt(n_sub)

    # ---------------- Paired t-test + FDR ----------------
    _, p_val = ttest_rel(erp1, erp2, axis=0)
    _, p_fdr = fdr_correction(p_val, alpha=fdr_alpha)
    sig_mask = p_fdr < fdr_alpha

    # ---------------- Plotting ----------------
    fig, ax = plt.subplots(figsize=(8, 2.4), dpi=320)

    # (Optional) Significant interval grey band
    # if sig_mask.any():
    #     idx = np.where(sig_mask)[0]
    #     seg_start = idx[0]
    #     for i in range(1, len(idx)):
    #         if idx[i] != idx[i - 1] + 1:
    #             ax.axvspan(times[seg_start], times[idx[i - 1]],
    #                        color='grey', alpha=.12)
    #             seg_start = idx[i]
    #     ax.axvspan(times[seg_start], times[idx[-1]],
    #                color='grey', alpha=.12)

    # ERP + SEM
    ax.plot(times, mean1, lw=2.2, color='blue', label=labels[0])
    ax.fill_between(times, mean1 - sem1, mean1 + sem1,
                    color='blue', alpha=.25)
    ax.plot(times, mean2, lw=2.2, color='red', label=labels[1])
    ax.fill_between(times, mean2 - sem2, mean2 + sem2,
                    color='red', alpha=.25)

    # Peak Annotation
    pk1_t = times[np.argmax(np.abs(mean1))]
    pk2_t = times[np.argmax(np.abs(mean2))]
    for pk_t in (pk1_t, pk2_t):
        ax.axvline(pk_t, ls='--', lw=.9, color='grey')
        ypos = ylim[1] * 0.85 if ylim else (
            max(mean1.max(), mean2.max()) * 0.85)
        # ax.text(pk_t + 5, ypos, f'{pk_t:.0f} ms',
        #         fontsize=8, rotation=90, va='top', ha='left', color='grey')

    # -------- Move axes to data 0 position --------
    # 1) Turn off default top / right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 2) Move bottom spine to y=0, left spine to x=0
    ax.spines['bottom'].set_position(('data', 0))
    ax.spines['left'].set_position(('data', 0))

    xt = ax.get_xticks()
    ax.set_xticks([t for t in xt if t != 0])   # 0 shows only on y-axis

    # 3) Show ticks only on "new" bottom / left
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')

    # 4) Slightly increase distance between labels and axes
    ax.tick_params(axis='x', pad=6, length=5, direction='out')
    ax.tick_params(axis='y', pad=6, length=5, direction='out')

    # -------- Other beautification --------
    # ax.set_xlabel('Time (ms)', fontsize=12)
    # ax.set_ylabel('TRF Amplitude (a.u.)', fontsize=12)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(times[0], times[-1])
    ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


# ------------------------------------------------------------------
# Main Function
# ------------------------------------------------------------------
if __name__ == '__main__':
    band = 'theta'     # ── Frequency band folder & filename tag
    cz_index = 29         # ── Index of Cz in 61 channels

    # 1. Read TRF
    aud_np, cal_np = load_group_trf(band)
    print(f'Data loaded: {aud_np.shape}, {cal_np.shape}')

    # 2. Extract Cz ERP
    erp_aud = aud_np[:, cz_index, :]   # shape: (subjects, times)
    erp_cal = cal_np[:, cz_index, :]

    # 3. Time vector
    n_times = erp_aud.shape[-1]
    times   = np.linspace(-200, 800, n_times, endpoint=False)


    # 4. Plotting
    out_svg = Path(f'results/{band}/erp_2cons_{band}.svg')
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    plot_erp_2cons_results_v2(
        erp_aud, erp_cal, times,
        labels=('LCL', 'HCL'),
        ylim=(-0.0015, 0.0015),
        save_path=out_svg
    )

    print(f'Plot saved: {out_svg.resolve()}')
