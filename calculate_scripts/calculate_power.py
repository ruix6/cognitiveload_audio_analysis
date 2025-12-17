import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
import seaborn as sns
from scipy.stats import norm
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False


fs = 250
duration = 10
t = np.arange(0, duration, 1/fs)

fs = 128  # sampling rate
nperseg = int(2 * fs)  # 256
noverlap = int(nperseg / 2)  # 128
df = fs / nperseg  # 0.5 Hz frequency resolution

# Define frequency bands
bands = {
    'delta (0.5–4 Hz)': (0.5, 4),
    'theta (4–8 Hz)': (4, 8),
    'alpha (8–13 Hz)': (8, 13),
    'beta (13–30 Hz)': (13, 30),
    'gamma (30–50 Hz)': (30, 50)
}

# load data
import os
psds = []

# load subject dirs
subject_dirs = os.listdir("data/fullband_data")

# load psds
psds_group1 = []  # low congnitive load(trial01-06)
psds_group2 = []  # high congnitive load(trial07-12)

for subject_dir in subject_dirs:
    # process low cognitive load trials
    for trial_num in range(1, 7):
        file_path = f"data/fullband_data/{subject_dir}/trial_{trial_num:02d}.npz"
        try:
            with np.load(file_path) as data:
                eeg_data = data['eeg']
                
            # Extract Cz channel (channel 29, index 28) and take the middle 4 minutes
            cz_signal = eeg_data[29, :]  
            center_samples = 4 * 60 * fs  # 30720 samples
            start = (len(cz_signal) - center_samples) // 2
            cz_cut = cz_signal[start:start + center_samples]
            
            # calculate power spectrum
            f, Pxx_i = welch(cz_cut, fs=fs, window='hann', 
                            nperseg=nperseg, noverlap=noverlap, 
                            scaling='density')
            psds_group1.append(Pxx_i)
        except Exception as e: 
            print(f"Error processing {file_path}: {str(e)}")
    
    # process high cognitive load trials
    for trial_num in range(7, 13):
        file_path = f"data/fullband_data/{subject_dir}/trial_{trial_num:02d}.npz" 
        try:
            with np.load(file_path) as data:
                eeg_data = data['eeg'] 
                
            # Extract Cz channel (channel 29, index 28) and take the middle 4 minutes
            cz_signal = eeg_data[29, :]  
            center_samples = 4 * 60 * fs  # 30720 samples
            start = (len(cz_signal) - center_samples) // 2
            cz_cut = cz_signal[start:start + center_samples]
            
            # calculate power spectrum
            f, Pxx_i = welch(cz_cut, fs=fs, window='hann', 
                            nperseg=nperseg, noverlap=noverlap, 
                            scaling='density')
            psds_group2.append(Pxx_i)
        except Exception as e: 
            print(f"Error processing {file_path}: {str(e)}")
# group calculate band powers
def calculate_band_powers(psds):
    band_powers = {band: [] for band in bands}
    for Pxx_i in psds:
        for name, (f_low, f_high) in bands.items():
            idx = np.logical_and(f >= f_low, f < f_high)
            power = np.sum(Pxx_i[idx]) * df
            band_powers[name].append(power)
    return band_powers

band_group1 = calculate_band_powers(psds_group1)
band_group2 = calculate_band_powers(psds_group2)

# statistical tests and visualization
plt.figure(figsize=(15, 8))
for i, (name, _) in enumerate(bands.items()):
    plt.subplot(2, 3, i+1)
    
    # plot histogram
    sns.histplot(band_group1[name], 
                color='blue', 
                element="step",  # use step function
                stat="density", 
                alpha=0.5,
                bins=30,  # fixed bin number
                kde=True,
                label='LCL')
    sns.histplot(band_group2[name], 
                color='red', 
                element="step",  # use step function
                stat="density", 
                alpha=0.5,
                bins=30,  # fixed bin number
                kde=True,
                label='HCL')
    # add statistical annotation
    from scipy.stats import ttest_ind
    t, p = ttest_ind(band_group1[name], band_group2[name])
    plt.title(f"{name}\n(p={p:.3f})")
    plt.xlabel("Power (V²)")
    plt.legend()

plt.tight_layout()
plt.savefig('results/fullbands/power_cz.svg', format='svg')
plt.show()

