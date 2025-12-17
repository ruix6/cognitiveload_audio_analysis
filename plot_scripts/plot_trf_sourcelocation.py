#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot TRF/ERP at Cz & peak source localization (fsaverage template)

Usage Instructions
--------
1. Install dependencies: pip install mne numpy matplotlib scipy
2. Prepare results/<band>/auditory_trf_<band>.npy and calculation_trf_<band>.npy
3. python this_script.py
"""
from __future__ import annotations
import pathlib, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from mne.stats import fdr_correction
import mne
from typing import Tuple, Optional, Union

# ------------------------------------------------------------
# 0. ★ One-time preparation of fsaverage template & Forward
# ------------------------------------------------------------
def prepare_fsaverage(subjects_dir: Union[str, pathlib.Path]) -> pathlib.Path:
    """
    Ensure subjects_dir/fsaverage/bem/fsaverage-oct-6-fwd.fif exists.
    If not, automatically download fsaverage and generate forward.
    """
    subjects_dir = pathlib.Path(subjects_dir).expanduser().absolute()
    subjects_dir.mkdir(parents=True, exist_ok=True)

    fs_path  = subjects_dir / 'fsaverage'
    fwd_file = fs_path / 'bem' / 'fsaverage-oct-6-fwd.fif'
    if fwd_file.exists():
        print(f'✅ Forward exists: {fwd_file}')
        return subjects_dir

    # 1) Download fsaverage
    print('⬇️  Downloading fsaverage (one-time operation, approx 1.5 GB)...')
    mne.datasets.fetch_fsaverage(subjects_dir=str(subjects_dir))

    # 2) Generate Source Space / BEM / Forward
    print('⚙️  Generating BEM / Source Space / Forward ...')
    src = mne.setup_source_space(
        'fsaverage', spacing='oct6', subjects_dir=str(subjects_dir),
        add_dist=False, n_jobs=1, verbose=False
    )
    model = mne.make_bem_model(
        subject='fsaverage', ico=4, conductivity=[0.3, 0.006, 0.3],
        subjects_dir=str(subjects_dir), verbose=False
    )
    bem = mne.make_bem_solution(model, verbose=False)

    # ★ Use a "dummy" Info (61 channels) just to get the forward matrix
    info_all = create_info_61ch(sfreq=128.)
    fwd = mne.make_forward_solution(
        info_all, trans='fsaverage', src=src, bem=bem,
        meg=False, eeg=True, mindist=5., n_jobs=1, verbose=False
    )
    mne.write_forward_solution(str(fwd_file), fwd, overwrite=True)
    print(f'✅ Forward written: {fwd_file}')
    return subjects_dir


# ------------------------------------------------------------
# 1. Generate Info (based on standard 10-20, 61 channels)
# ------------------------------------------------------------
def create_info_61ch(sfreq: float = 128.) -> mne.Info:
    """
    Your own convert_data_to_ndvars.create_montage() should return a
    MNE Info with electrode coordinates attached; this is just a placeholder.
    """
    from convert_data_to_ndvars import create_montage
    info = create_montage(sfreq=sfreq)
    # If average reference is needed, uncomment the next line
    # info.set_eeg_reference('average', projection=True)
    return info


# ------------------------------------------------------------
# 2. Group average peak source localization
# ------------------------------------------------------------
def localize_peak(
    trf_np: np.ndarray,            # shape: (subjects, channels, times)
    times: np.ndarray,
    info: mne.Info,
    subjects_dir: Union[str, pathlib.Path],
    peak_from: float = 0., peak_to: float = 600.,
    inverse_method: str = 'dSPM',
    snr: float = 3.,
) -> Tuple[mne.SourceEstimate, float]:
    """Return (stc, pk_time_ms)"""
    gavg   = trf_np.mean(axis=0)                # (channels, times)
    t_mask = (times >= peak_from) & (times <= peak_to)
    pk_idx = np.argmax(np.abs(gavg[:, t_mask]).max(axis=0))
    pk_time = float(times[t_mask][pk_idx])      # ms
    print(f'🔍 Peak time ≈ {pk_time:.1f} ms')

    # --- Construct EvokedArray with only 1 time point ---
    data_pk = gavg[:, t_mask][:, pk_idx][:, None]   # shape (n_ch, 1)
    # ★ tmin unit must be "seconds" not samples !!
    evo_pk = mne.EvokedArray(data_pk, info, tmin=pk_time / 1000.)
    evo_pk.set_eeg_reference('average', projection=True)

    # --- Inversion ---
    fwd_file = pathlib.Path(subjects_dir) / 'fsaverage' / 'bem' / 'fsaverage-oct-6-fwd.fif'
    fwd      = mne.read_forward_solution(str(fwd_file), verbose=False)
    noise_cov = mne.make_ad_hoc_cov(info, std=1e-3)

    inverse_op = mne.minimum_norm.make_inverse_operator(
        info, fwd, noise_cov, loose=0.2, depth=0.8, verbose=False
    )
    lambda2 = 1. / snr**2
    stc = mne.minimum_norm.apply_inverse(
        evo_pk, inverse_op, lambda2, method=inverse_method,
        pick_ori=None, verbose=False
    )
    # # ----------------- ❶ Normalization -----------------
    # stc_norm = stc.copy()                     # Do not modify original STC
    # vmax      = np.abs(stc_norm.data).max()   # Global max amplitude
    # stc_norm._data /= vmax                    # Scale to [-1, 1]

    # # ----------------- ❷ Re-plot ----------------
    # brain = stc_norm.plot(
    #     subject='fsaverage', subjects_dir=subjects_dir,
    #     hemi='both', views='lateral',
    #     colormap='RdBu_r', time_viewer=False, backend='pyvistaqt',
    #     clim=dict(kind='value', lims=[-1.0, 0.0, 1.0]),  # Use normalized threshold
    # )
    vmax = np.nanpercentile(np.abs(stc.data), 95)
    mne.viz.set_3d_backend('pyvistaqt')    # ← or 'browser' / 'qt'

    brain = stc.plot(
        subject='fsaverage', subjects_dir=subjects_dir,
        hemi='both', views='lateral',
        initial_time=stc.times[0],
        colormap='RdBu_r',
        clim=dict(kind='value', lims=[0.8*vmax,0.9*vmax,vmax]),
        time_viewer=False,                 # ← Key: disable widgets
        backend='pyvistaqt',                       # ← Can be omitted if set_3d_backend is used
    )
    
    # —— Save multiple views —— #
    out_dir = Path('results') / BAND / 'fig_peak_views'
    out_dir.mkdir(parents=True, exist_ok=True)

    views = ['lateral', 'medial', 'rostral', 'caudal',
             'dorsal', 'ventral', 'frontal', 'parietal',
             'axial', 'sagittal', 'coronal']
    for view in views:
        brain.show_view(view=view)
        brain.save_image(str(out_dir / f'peak_{view}.png'))
    return stc, pk_time


# ------------------------------------------------------------
# 3. Read TRF Data
# ------------------------------------------------------------
def load_group_trf(
    band: str = 'fullband',
    result_dir: Union[str, Path] = 'results',
):
    root = Path(result_dir) / band
    aud = np.load(root / f'auditory_trf_{band}.npy', allow_pickle=True)
    cal = np.load(root / f'calculation_trf_{band}.npy', allow_pickle=True)
    return aud, cal


# ------------------------------------------------------------
# 4. ERP/TRF Plotting
# ------------------------------------------------------------
def plot_erp_2cons_results_v2(
    erp1: np.ndarray,
    erp2: np.ndarray,
    times: np.ndarray,
    labels: Tuple[str, str] = ('Low', 'High'),
    ylim: Optional[Tuple[float, float]] = None,
    fdr_alpha: float = 0.05,
    save_path: Optional[Union[str, Path]] = None
):
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'axes.linewidth': 1.2,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })
    erp1, erp2 = np.asarray(erp1), np.asarray(erp2)
    n_sub, n_t = erp1.shape
    mean1, mean2 = erp1.mean(0), erp2.mean(0)
    sem1 = erp1.std(0, ddof=1) / np.sqrt(n_sub)
    sem2 = erp2.std(0, ddof=1) / np.sqrt(n_sub)

    _, p_val = ttest_rel(erp1, erp2, axis=0)
    _, p_fdr = fdr_correction(p_val, alpha=fdr_alpha)

    fig, ax = plt.subplots(figsize=(8, 2.4), dpi=320)
    ax.plot(times, mean1, lw=2.2, color='blue', label=labels[0])
    ax.fill_between(times, mean1 - sem1, mean1 + sem1, color='blue', alpha=.25)
    ax.plot(times, mean2, lw=2.2, color='red', label=labels[1])
    ax.fill_between(times, mean2 - sem2, mean2 + sem2, color='red', alpha=.25)

    # Add vertical line at peak
    pk1_t = times[np.argmax(np.abs(mean1))]
    pk2_t = times[np.argmax(np.abs(mean2))]
    for pk_t in (pk1_t, pk2_t):
        ax.axvline(pk_t, ls='--', lw=.9, color='grey')

    # Axis style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_position(('data', 0))
    ax.spines['left'].set_position(('data', 0))
    ax.set_xticks([t for t in ax.get_xticks() if t != 0])
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='x', pad=6, length=5, direction='out')
    ax.tick_params(axis='y', pad=6, length=5, direction='out')
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(times[0], times[-1])
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


# ------------------------------------------------------------
# 5. Main Program
# ------------------------------------------------------------
if __name__ == '__main__':
    BAND          = 'delta'      # Result folder name
    CZ_INDEX      = 29           # Index of Cz in 61 channels
    SUBJECTS_DIR = prepare_fsaverage('/eelbrain-mtrf')  # Will automatically download & generate

    # 1. Read TRF
    aud_np, cal_np = load_group_trf(BAND)
    print(f'Data shape: aud {aud_np.shape}, cal {cal_np.shape}')

    # 2. Cz ERP Plotting
    erp_aud = aud_np[:, CZ_INDEX, :]
    erp_cal = cal_np[:, CZ_INDEX, :]
    times   = np.linspace(-200, 800, erp_aud.shape[-1], endpoint=False)

    out_svg = Path(f'results/{BAND}/erp_2cons_{BAND}.svg')
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    plot_erp_2cons_results_v2(
        erp_aud, erp_cal, times,
        labels=('LCL', 'HCL'),
        ylim=(-0.0015, 0.0015),
        save_path=out_svg
    )
    print(f'ERP plot saved: {out_svg.resolve()}')

    # 3. Source localization: Using condition difference (Low – High)
    diff_np = aud_np - cal_np
    info    = create_info_61ch(sfreq=128.)

    stc, pk_ms = localize_peak(
        diff_np, times, info,
        subjects_dir=SUBJECTS_DIR,
        peak_from=0, peak_to=600,
        inverse_method='MNE'
    )
    out_stc = Path(f'results/{BAND}/peak_MNE.stc')
    stc.save(str(out_stc), overwrite=True)   # Save .stc for reproduction
    print(f'SourceEstimate saved to {out_stc}')
    print(f'Peak time ≈ {pk_ms:.1f} ms, can be viewed interactively in the popped-up Brain window')