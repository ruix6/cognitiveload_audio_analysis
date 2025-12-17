import mne
from scipy.signal import butter, lfilter
import numpy as np
import os

def butter_bandpass_filter(data, lowcut, highcut, fs, order):
    low = lowcut * 2 / fs
    high = highcut * 2 / fs
    b, a = butter(order, [low, high], btype='bandpass')
    y = lfilter(b, a, data)
    return y

def get_start_end_time(events):
    start_time = []
    end_time = []
    temp_list = [events[i][2] for i in range(events.shape[0])]
    # 去除重复项
    temp_list = list(set(temp_list))
    begin_id = temp_list[-2]
    end_id = temp_list[-1]
    for i in range(events.shape[0]):
        if events[i][2] == begin_id and events[i+1][2] == end_id:
            start_time.append(events[i][0]+1)
            end_time.append(events[i+1][0])
    return start_time, end_time    

def truncate_large_values(data, threshold=100):
    data[data > threshold] = threshold
    data[data < -threshold] = -threshold
    return data

def process_auditory(sub_id, output_dir):
    """Process Auditory Task (Trials 1-6)"""
    print(f"[{sub_id}] Processing Auditory Task...")
    
    eeg_file_path = os.path.join('original_data', sub_id, 'auditory', f'{sub_id}_auditory.set')
    
    if not os.path.exists(eeg_file_path):
        print(f"[{sub_id}] Auditory file not found: {eeg_file_path}")
        return

    try:
        # Read raw data
        raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)
        
        # Filter
        raw.filter(0.5, 32, fir_design='firwin')
        
        # Reference
        raw.set_eeg_reference('average', projection=True)
        raw.apply_proj()
        
        # Events
        events, _ = mne.events_from_annotations(raw)
        start_time, end_time = get_start_end_time(events)
        
        if len(start_time) < 6:
            print(f"[{sub_id}] Warning: Not enough auditory trials found. Found {len(start_time)}.")
        
        # Load and filter audio (1-6)
        audio_files = ['一.npy', '二.npy', '三.npy', '四.npy', '五.npy', '六.npy']
        audios = []
        for af in audio_files:
            a = np.load(os.path.join('./audio', af))
            a = butter_bandpass_filter(a.T, 0.5, 32, 128, 4).T
            audios.append(a)
            
        data = raw.get_data(units='uV')
        
        # Process and save trials 1-6
        for i in range(min(6, len(start_time))):
            trial_data = data[:, start_time[i]:end_time[i]]
            trial_data = truncate_large_values(trial_data)
            
            output_path = os.path.join(output_dir, f'trial_{i+1:02d}.npz')
            np.savez(output_path, eeg=trial_data, envelope=audios[i])
            print(f"Saved {output_path}")
            
    except Exception as e:
        print(f"[{sub_id}] Error processing auditory: {e}")

def process_calculation(sub_id, output_dir):
    """Process Calculation Task (Trials 7-12)"""
    print(f"[{sub_id}] Processing Calculation Task...")
    
    eeg_file_path = os.path.join('original_data', sub_id, 'calculation', f'{sub_id}_calculation.set')
    
    if not os.path.exists(eeg_file_path):
        print(f"[{sub_id}] Calculation file not found: {eeg_file_path}")
        return

    try:
        # Read raw data
        raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)
        
        # Filter
        raw.filter(0.5, 32, fir_design='firwin')
        
        # Reference
        raw.set_eeg_reference('average', projection=True)
        raw.apply_proj()
        
        # Events
        events, _ = mne.events_from_annotations(raw)
        start_time, end_time = get_start_end_time(events)
        
        if len(start_time) < 6:
            print(f"[{sub_id}] Warning: Not enough calculation trials found. Found {len(start_time)}.")
        
        # Load and filter audio (7-12)
        audio_files = ['七.npy', '八.npy', '九.npy', '十.npy', '十一.npy', '十二.npy']
        audios = []
        for af in audio_files:
            a = np.load(os.path.join('./audio', af))
            a = butter_bandpass_filter(a.T, 0.5, 32, 128, 4).T
            audios.append(a)
            
        data = raw.get_data(units='uV')
        
        # Process and save trials 7-12
        for i in range(min(6, len(start_time))):
            trial_data = data[:, start_time[i]:end_time[i]]
            trial_data = truncate_large_values(trial_data)
            
            output_path = os.path.join(output_dir, f'trial_{i+7:02d}.npz')
            np.savez(output_path, eeg=trial_data, envelope=audios[i])
            print(f"Saved {output_path}")
            
    except Exception as e:
        print(f"[{sub_id}] Error processing calculation: {e}")

def main():
    # Process sub_01 to sub_31
    for i in range(1, 32):
        sub_id = f'sub_{i:02d}'
        
        # Ensure output directory exists
        output_dir = os.path.join('data', sub_id)
        os.makedirs(output_dir, exist_ok=True)
        
        process_auditory(sub_id, output_dir)
        process_calculation(sub_id, output_dir)

if __name__ == "__main__":
    main()
