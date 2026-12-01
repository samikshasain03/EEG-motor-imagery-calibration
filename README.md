# Decoding Imagined Hand Movement from EEG

This project studies whether machine-learning models can tell if a person is imagining moving their left or right hand from their EEG signals.

It compares two approaches:

- **CSP + LDA**, a classical signal-processing and machine-learning pipeline.
- **EEGNet-style CNN**, a convolutional neural network designed for EEG data.

It also explores whether a small number of labeled examples from a new person can improve the CNN’s predictions for that person.

## Dataset

The EEG recordings come from the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/).

The project uses runs 4, 8, and 12, which contain imagined left- and right-hand movements, from participants 1–109. The cue shown during each recording provides the label for each trial.

**The EEG data are not included in this GitHub repository.** When you run `main.py` with an internet connection, MNE downloads the required recordings from PhysioNet. The first run may take a while because it downloads data for many participants. You do not need to download or upload the dataset ZIP yourself.

## Signal processing

For each recording, the preprocessing script:

1. Applies a common average reference across the EEG channels.
2. Filters the signals to keep frequencies from 8 to 30 Hz, covering the mu and beta ranges commonly studied in motor imagery.
3. Extracts each signal segment from 1 to 4 seconds after the cue.
4. Resamples the segments to 160 Hz.
5. Saves the processed signals and their left- or right-hand labels as compressed files in `data/processed/`.

Each saved signal segment has 64 channels and 481 time points.

## Experimental setup

Participants are separated into three groups:

- 76 participants for training
- 16 participants for validation
- 17 participants for testing

Each participant belongs to only one group. Balanced accuracy gives equal importance to correctly recognizing left-hand and right-hand imagery.

### Results

| Model | Approach | Test balanced accuracy |
|---|---|---:|
| CSP + LDA | CSP finds spatial patterns that distinguish the two classes; LDA classifies them. | 55.9% |
| EEGNet-style CNN | Convolutions learn patterns across EEG channels and time. | 59.2% |

On this participant split, EEGNet scored 3.3 percentage points higher than CSP + LDA. These results measure performance on the selected test participants; they do not guarantee the same performance on other participants.

### Brief calibration experiment

The calibration experiment starts with the trained EEGNet model and adapts its final classifier using 0, 4, or 8 labeled clips from each test participant’s run 4. It evaluates the adapted model on that participant’s clips from runs 8 and 12. The calibration clips are evenly divided between left- and right-hand imagery.

| Labeled clips per participant | Mean balanced accuracy across 17 test participants |
|---:|---:|
| 0 | 58.92% |
| 4 | 59.65% |
| 8 | 59.86% |

Using 8 clips increased the average balanced accuracy by 0.94 percentage points compared with using 0 clips. Seven participants improved, five tied, and five had lower scores.

The 58.92% result differs from the 59.2% EEGNet result above because the calibration experiment evaluates only runs 8 and 12 and averages the score across participants.

This calibration study is exploratory. It was designed after the initial test results were inspected and uses one participant split and one selection of calibration clips.

## Requirements

- Python 3.10 or newer
- Internet access for the initial EEG data download
- No GPU is required; the scripts can run on a CPU

## Installation

Open a terminal in the repository’s main folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install mne matplotlib numpy scikit-learn scipy pandas torch pooch


If PowerShell blocks environment activation, run:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

Run the project
Run these commands from the repository’s main folder:
python main.py
python train_csp.py
python train_eegnet.py
python calibrate.py

main.py downloads and preprocesses the recordings. It saves the processed data in data/processed/. It also opens a plot for the first participant; close the plot window so the script can continue processing the remaining participants.

After preprocessing finishes, run the model scripts. They use the processed data and save their results under reports/. The calibration script requires the processed data and the trained EEGNet model.

The initial download and preprocessing can take a while. Later runs can reuse the downloaded and processed data already on your computer.
Repository contents
- main.py — downloads and preprocesses the EEG recordings.
- train_csp.py — trains and evaluates the CSP + LDA model.
- train_eegnet.py — trains and evaluates the EEGNet-style CNN.
- calibrate.py — runs the brief participant-calibration experiment.
- data/ — downloaded and processed data created when the scripts run; not included in this repository.
- reports/ — plots, model outputs, and participant-level results created when the scripts run.
