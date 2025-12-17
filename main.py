from eelbrain_trf import Booster
import eelbrain
import numpy as np
from scipy.signal import welch
from scipy.stats import entropy
from nolds import sampen
from nolds import lyap_r
import matplotlib.pyplot as plt
from scipy.stats import zscore
import pandas as pd
from scipy.stats import ttest_1samp, ttest_rel
from mne.stats import fdr_correction, f_mway_rm
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['Times New Roman']

def spectral_entropy(signal, fs=128):
    f, Pxx = welch(signal, fs=fs, nperseg=128)
    Pxx = Pxx / np.sum(Pxx)
    return entropy(Pxx)

def calculate_peak_time(x):
    time = np.arange(-200, 800, 1000/x.shape[0])
    x_peak = np.argmax(np.abs(x))
    x_peak_time = time[x_peak]

    return x_peak_time

def plot_trf(auditory, calculation, save_path):
    x = np.arange(-200, 800, 1000/auditory.shape[0])

    plt.figure(figsize=(8, 2))
    plt.plot(x, auditory, color='#9932bc', label='auditory', linewidth=2.5)
    plt.plot(x, calculation, color='#008B8B', label='calculation', linewidth=2.5)
    # Plot y=0
    plt.axhline(y=0, color='black', linewidth=1)
    plt.axvline(x=0, color='black', linewidth=1)
    # Calculate peak time for auditory
    auditory_peak_time = calculate_peak_time(auditory)
    calculation_peak_time = calculate_peak_time(calculation)

    plt.axvline(x=auditory_peak_time, color='gray', linewidth=2, linestyle='--', alpha=0.5)
    plt.axvline(x=calculation_peak_time, color='gray', linewidth=2, linestyle='--', alpha=0.5)
    #plt.yticks([-200, 0, 200, 400, 600, 800])
    #plt.legend(loc='upper right')
    plt.xlabel('Time (ms)')
    plt.ylabel('TRF Weights (a.u.)')#\nZ-score')
    plt.savefig(save_path, format='svg', dpi=900, bbox_inches='tight')

def plot_erp_2cons_results(group_kernel_auditory, group_kernel_calculation, subs, con_labels=['Condition1', 'Condition2'],
                     ylim=[-0.002, 0.0025], p_threshold=0.05, labelpad=25, save_path=None):

    """

    """

    erp1 = []
    erp2 = []
    for i in range(len(subs)):
        erp1.append(group_kernel_auditory[i].mean('case')[29])
        erp2.append(group_kernel_calculation[i].mean('case')[29])

    erp1 = np.array(erp1)
    erp2 = np.array(erp2)
    times = np.arange(-200, 800, 1000/np.shape(erp1)[1])

    n_subjects = np.shape(erp1)[0]

    # Average ERPs
    avg1 = np.average(erp1, axis=0)
    avg2 = np.average(erp2, axis=0)
    # calcualte the SEM for each time-point
    err1 = np.std(erp1, axis=0, ddof=0)/np.sqrt(n_subjects)
    err2 = np.std(erp2, axis=0, ddof=0)/np.sqrt(n_subjects)

    # Statistical analysis
    t_vals, p_vals = ttest_rel(erp1, erp2, axis=0)
    # FDR correction
    # rejects, p_fdr_corrected = fdr_correction(p_vals, alpha=p_threshold)
    
    plt.figure(figsize=(8, 2))
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(3)
    ax.spines["left"].set_position(("data", 0))
    ax.spines["bottom"].set_linewidth(3)
    ax.spines['bottom'].set_position(('data', 0))
    
    # Mark significant time windows
    tstep = (times[-1]-times[0])/len(times)
    for i, p_val in enumerate(p_vals):
        if p_val < 0.05:
            plt.fill_between([times[i], times[i]+tstep], [ylim[1]], [ylim[0]],
                             facecolor='gray', alpha=0.1)

    # Plot ERP with statistical results
    plt.fill_between(times, avg1+err1, avg1-err1, alpha=0.2, label=con_labels[0])
    plt.fill_between(times, avg2+err2, avg2-err2, alpha=0.2, label=con_labels[1])
    plt.plot(times, avg1, alpha=0.9)
    plt.plot(times, avg2, alpha=0.9)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    #plt.ylim(ylim[0], ylim[1])
    #plt.ylabel(r'Amplitude', fontsize=16, labelpad=labelpad)
    plt.xlabel('Time (ms)', fontsize=16)

    plt.legend()
    if save_path:
        plt.savefig(save_path, format='svg', dpi=900, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def calculate_trf(subs, subs_, band='full'):
    group_kernel_auditory = []
    group_kernel_calculation = []
    scores_all = []
    eeg = []

    for i in tqdm(range(len(subs))):
        sub = subs[i]
        sub_ = subs_[i]
        filelist = [f'data/{band}_data/{sub}/trial_{i:02}.npz' for i in range(1, 13)]
        booster = Booster(filelist, sfreq=128, tmin=-0.150, tmax=0.750, partition=5, length_cut=4*60)
        kernels, scores, time_vector = booster.get_results()
        if sub_:  
            combined_kernel_auditory = eelbrain.combine(kernels[6:], 'time')
            combined_kernel_calculation = eelbrain.combine(kernels[:6], 'time')
        else:
            combined_kernel_auditory = eelbrain.combine(kernels[:6], 'time')
            combined_kernel_calculation = eelbrain.combine(kernels[6:], 'time')

        group_kernel_auditory.append(combined_kernel_auditory)
        group_kernel_calculation.append(combined_kernel_calculation)

        scores_all.append(scores)
        eeg.append(booster.eeg)

    return group_kernel_auditory, group_kernel_calculation, scores_all, eeg

def save_scores(subs, scores_all, band):
    temp = [8, 9, 13, 14, 17, 18, 22, 23, 26, 27, 30, 31]
    # Save to excel
    df = pd.DataFrame()
    df['subs'] = subs
    for i in range(12):
        df[f'trial_{i+1}'] = [np.mean(scores_all[j][i]) for j in range(len(subs))]

    df.to_excel(f'results/{band}/scores1_{band}.xlsx', index=False)

    df1 = pd.DataFrame()
    df1['subs'] = subs
    for i in range(12):
        df1[f'trial_{i+1}'] = [np.mean(scores_all[j][i][temp]) for j in range(len(subs))]
    df1.to_excel(f'results/{band}/scores2_{band}.xlsx', index=False)

def save_peak_times(group_kernel_auditory, group_kernel_calculation, subs, band):
    peak_times_auditory = []
    peak_times_calculation = []

    peak_values_auditory = []
    peak_values_calculation = []

    for i in range(len(subs)):
        auditory = np.array(group_kernel_auditory[i].mean('case')[29])
        calculation = np.array(group_kernel_calculation[i].mean('case')[29])
        peak_times_auditory.append(calculate_peak_time(auditory))
        peak_times_calculation.append(calculate_peak_time(calculation))
        peak_values_auditory.append(np.max(np.abs(auditory)))
        peak_values_calculation.append(np.max(np.abs(calculation)))
    
    df = pd.DataFrame()
    df['subs'] = subs
    df['peak_times_auditory'] = peak_times_auditory
    df['peak_times_calculation'] = peak_times_calculation
    df['peak_values_auditory'] = peak_values_auditory
    df['peak_values_calculation'] = peak_values_calculation
    df.to_excel(f'results/{band}/peak_times_{band}.xlsx', index=False)


if __name__ == '__main__':
    band = 'alpha'
    subs = [f'sub_{i:02}' for i in range(1, 32)]
    subs_ = [0, 0, 1, 0, 1, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 1, 0, 0, 1, 0, 0, 0]

    group_kernel_auditory, group_kernel_calculation, scores_all, eeg = calculate_trf(subs, subs_, band=band)# Calculate TRF
    save_scores(subs, scores_all, band=band)# Save accuracy
    save_peak_times(group_kernel_auditory, group_kernel_calculation, subs, band=band)# Save peak times
    plot_erp_2cons_results(group_kernel_auditory, group_kernel_calculation, subs, con_labels=['Low Cognative Workload', 'High Cognative Workload'],
                           save_path=f'results/{band}/erp_2cons_{band}.svg')# Plot ERP

    selected = [i for i in range(19)]
    combined_kernel_auditory = eelbrain.combine([group_kernel_auditory[i] for i in selected], 'auditory')
    combined_kernel_calculation = eelbrain.combine([group_kernel_calculation[i] for i in selected], 'calculation')

    # Calculate peaks
    auditory = np.array(combined_kernel_auditory.mean('case')[29])
    calculation = np.array(combined_kernel_calculation.mean('case')[29])
    plot_trf(auditory, calculation, save_path=f'results/{band}/trf_cz_{band}.svg')
    x = np.arange(-200, 800, 1000/auditory.shape[0])
    peak_auditory = np.argmax(np.abs(auditory))
    peak_calculation = np.argmax(np.abs(calculation))
    peak_auditory_time = x[peak_auditory]
    peak_calculation_time = x[peak_calculation]

    p1 = eelbrain.plot.TopoButterfly(combined_kernel_auditory.mean('case'), title='Low Cognative Workload')
    p1.set_time(peak_auditory_time/1000)
    p1.plot_colorbar()
    #p1.set_vlim(0.004)
    p1.save(f'results/{band}/auditory_{band}.svg', format='svg', dpi=900, bbox_inches='tight')

    p2 = eelbrain.plot.TopoButterfly(combined_kernel_calculation.mean('case'), title='High Cognative Workload')
    p2.set_time(peak_calculation_time/1000)
    p2.plot_colorbar()
    #p2.set_vlim(0.004)
    p2.save(f'results/{band}/calculation_{band}.svg', format='svg', dpi=900, bbox_inches='tight')

    se = np.zeros((len(subs), 12, 61))
    for i in range(len(eeg)):
        for j in range(12):
            temp_eeg = np.array(eeg[i][j])
            for k in range(61):
                se[i, j, k] = spectral_entropy(temp_eeg[:, k])

    np.save(f'results/{band}/se_{band}.npy', se)

    # Save TRF and EEG data for auditory and calculation to npy
    auditory_trf = np.array(combined_kernel_auditory)
    calculation_trf = np.array(combined_kernel_calculation)
    np.save(f'results/{band}/auditory_trf_{band}.npy', auditory_trf)
    np.save(f'results/{band}/calculation_trf_{band}.npy', calculation_trf)
    np.save(f'results/{band}/eeg_{band}.npy', eeg)




# temp = [8, 9, 13, 14, 17, 18, 22, 23, 26, 27, 30, 31]
# for i in range(len(subs)):
#     print(f'受试者{subs[i]}:')
#     for j in range(12):
#         print(f'trial {j+1}: {np.mean(scores_all[i][j][temp]):.4f}', end=' ')
#     print()

# print('-----------------------------------')
# for i in range(len(subs)):
#     print(f'受试者{subs[i]}:')
#     for j in range(12):
#         print(f'trial {j+1}: {np.mean(scores_all[i][j]):.4f}', end=' ')
#     print()



