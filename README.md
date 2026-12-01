# Decoding imagined hand movement from EEG

Can a model recognize whether a new participant was asked to imagine moving their left or right hand? This project compares a classical signal-processing model with an EEGNet-style convolutional neural network on recordings from 109 participants. A follow-up experiment asks how much the neural network benefits from seeing a few labeled examples from each new person.

## From EEG recordings to model inputs

The data come from the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/). Runs 4, 8, and 12 contain the left- and right-fist imagery task. Each recording contains 64 EEG channels. The cue provides the label for each trial.

1. Subtract the average across electrodes at each time point to give the channels a common reference.
2. Apply an 8–30 Hz band-pass filter to retain the mu and beta frequency ranges associated with movement.
3. Extract the signal from 1 to 4 seconds after each cue and resample each clip to 160 Hz. Including both endpoints gives 481 time points per channel.

## How well do the models transfer to new people?

Both models use the same participant split: 76 for training, 16 for validation, and 17 for testing. Each participant belongs to exactly one group. Balanced accuracy gives equal weight to recognizing left- and right-hand cues.

| Model | What it learns | Test balanced accuracy |
|---|---|---:|
| CSP + LDA | Common Spatial Patterns (CSP) learns combinations of electrodes that distinguish the two classes. Linear Discriminant Analysis (LDA) classifies their log power. | 55.9% |
| EEGNet-style CNN | Convolutions learn patterns over time and across electrodes. Validation loss selects the training checkpoint. | 59.2% |

EEGNet scored **3.3 percentage points higher** on this split. Both scores pool clips from all three test runs.

## Does brief calibration help?

For each new participant, the model starts from the same trained EEGNet weights. It uses 0, 4, or 8 labeled clips from run 4 to adapt its final classifier. The calibration clips are evenly divided between hands. Every setting is evaluated on the same clips from runs 8 and 12. Validation participants were used to select the learning rate.

| Labeled clips per person | Mean balanced accuracy across 17 test participants |
|---:|---:|
| 0 | 58.92% |
| 4 | 59.65% |
| 8 | 59.86% |

Eight clips yielded an average gain of **0.94 percentage points** over zero clips. Seven participants improved, five tied, and five declined. The zero-clip score differs from the 59.2% above because this experiment uses only the later runs and gives each participant equal weight.

![Balanced accuracy with 0, 4, and 8 calibration clips. Gray lines represent individuals and the teal line shows their average.](reports/calibration_plot.png)

The calibration study was designed after inspecting the initial test results. Its findings are exploratory and come from one participant split and one selection of calibration clips.

## Run the project

From the project root in PowerShell, with your Python environment active:

```powershell
python -m pip install mne numpy scipy pandas matplotlib scikit-learn torch pooch
New-Item -ItemType Directory -Force data/physionet | Out-Null
python scripts/main.py
python scripts/train_csp.py
python scripts/train_eegnet.py
python scripts/calibrate.py
```

The first script downloads the selected recordings and saves labeled clips in `data/processed/`. Close the example plot window to let preprocessing continue. All four scripts run on CPU. If the raw recordings, processed clips, participant split, and trained EEGNet checkpoint are already present, the last command reruns the calibration experiment on its own.

The `reports/` folder contains the participant split, each model’s participant scores, the EEGNet training history and checkpoint, and the calibration scores and plot.

## References

- Schalk et al. [BCI2000: A General-Purpose Brain–Computer Interface System](https://doi.org/10.1109/TBME.2004.827072).
- Lawhern et al. [EEGNet: A Compact Convolutional Neural Network for EEG-Based Brain–Computer Interfaces](https://doi.org/10.1088/1741-2552/aace8c).
