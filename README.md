This project is source code of the paper: **Cognitive load affects continuous speech perception by weakening the intensity of neural envelope tracking rather than altering its timing**

# Cognitive Load Audio Analysis

This project analyzes cognitive load using EEG data and audio features. It includes scripts for data processing, feature calculation (Power, Spectral Entropy), TRF (Temporal Response Function) analysis, and visualization of results.

## Project Structure

- **audio/**: Contains audio stimuli files.
- **calculate_scripts/**: Scripts for calculating EEG features like Power and Spectral Entropy (SE).
- **fsaverage/**: FreeSurfer brain template files for source localization.
- **plot_scripts/**: Scripts for plotting results (TRF, connectivity, peak analysis, etc.).
- **results/**: Stores analysis results, including figures and calculated metrics.
- **generate_data_all.py**: Script for generating processed data.
- **main.py**: Main entry point for the analysis pipeline.
- **eelbrain_trf.py**: TRF analysis using the Eelbrain library.
- **convert_data_to_ndvars.py**: Utility to convert data to Eelbrain NDVars format.

## Requirements

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

Source estimation need **fsaverage**.

## Key Dependencies

- **Data Analysis**: `numpy`, `pandas`, `scipy`
- **EEG/MEG Analysis**: `mne`, `eelbrain`, `mne-connectivity`
- **Visualization**: `matplotlib`, `seaborn`, `nilearn`
- **Other**: `nolds` (nonlinear measures), `statsmodels`

## Usage

1. Ensure all dependencies are installed.
2. Place raw data in the appropriate directories (if not already present).
3. Run `main.py` or specific scripts in `calculate_scripts/` to perform analysis.
4. Use scripts in `plot_scripts/` to visualize the results.
