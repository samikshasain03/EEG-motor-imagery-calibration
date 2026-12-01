from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
REPORTS = PROJECT / "reports"

torch.set_num_threads(2)
mne.set_log_level("ERROR")


# Same architecture as train_eegnet.py, so we can load your saved weights.
class EEGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, (1, 63), padding=(0, 31), bias=False),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (64, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
            nn.Conv2d(16, 16, (1, 15), padding=(0, 7), groups=16, bias=False),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(240, 2)


def get_run_numbers(subject, saved_labels):
    """Match each saved clip to its original recording: run 4, 8, or 12."""
    runs, labels = [], []

    for run in (4, 8, 12):
        name = f"S{subject:03d}R{run:02d}.edf"
        matches = list((DATA / "physionet").rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Expected one copy of {name}, found {len(matches)}")

        with mne.io.read_raw_edf(matches[0], preload=False) as raw:
            events, codes = mne.events_from_annotations(raw)
            epochs = mne.Epochs(
                raw, events,
                event_id={"left": codes["T1"], "right": codes["T2"]},
                tmin=1, tmax=4, baseline=None, preload=True,
                reject_by_annotation=True,
            )
            labels.extend((epochs.events[:, 2] == codes["T2"]).astype(int))
            runs.extend([run] * len(epochs))

    if not np.array_equal(labels, saved_labels):
        raise ValueError(f"Run labels did not match the saved clips for subject {subject}")
    return np.asarray(runs)


def get_features(subject, model, checkpoint):
    with np.load(DATA / "processed" / f"subject_{subject:03d}.npz") as data:
        signals, labels = data["X"], data["y"]

    runs = get_run_numbers(subject, labels)
    signals = (signals * 1_000_000 - checkpoint["channel_mean"]) / checkpoint["channel_std"]
    signals = torch.from_numpy(signals.astype(np.float32))

    # Compute each clip's features once. Only the final classifier is personalized.
    with torch.no_grad():
        features = torch.cat([
            model.features(batch[:, None]).flatten(1)
            for batch in signals.split(16)
        ])
    return features, torch.from_numpy(labels).long(), runs


def score_person(features, labels, runs, original_head, count, rate):
    head = nn.Linear(original_head.in_features, 2)
    head.load_state_dict(original_head.state_dict())

    if count:
        # 4 clips = first 2 left + first 2 right; 8 clips = first 4 of each.
        chosen = []
        for hand in (0, 1):
            indices = np.flatnonzero((runs == 4) & (labels.numpy() == hand))
            if len(indices) < count // 2:
                raise ValueError("Too few first-run examples for this calibration size")
            chosen.extend(indices[:count // 2])

        optimizer = torch.optim.SGD(head.parameters(), lr=rate)
        for _ in range(10):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(features[chosen]), labels[chosen])
            loss.backward()
            optimizer.step()

    # Every setting is scored on exactly the same later clips.
    later = runs != 4
    with torch.no_grad():
        predictions = head(features[later]).argmax(1).numpy()
    return balanced_accuracy_score(labels[later].numpy(), predictions)


# Load the local checkpoint created by your own train_eegnet.py.
checkpoint = torch.load(
    REPORTS / "eegnet_model.pt", map_location="cpu", weights_only=False
)
model = EEGNet()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

split = pd.read_csv(REPORTS / "participant_split.csv")
rows = []
rates = [0.001, 0.01, 0.05]

for phase in ("validation", "test"):
    people = split.loc[split["split"] == phase, "subject"]

    for subject in people:
        print(f"{phase}: person {subject}", flush=True)
        features, labels, runs = get_features(subject, model, checkpoint)

        for rate in rates:
            for count in (0, 4, 8):
                score = score_person(features, labels, runs, model.classifier, count, rate)
                rows.append({
                    "split": phase,
                    "subject": subject,
                    "learning_rate": rate,
                    "calibration_clips": count,
                    "balanced_accuracy": score,
                })

    if phase == "validation":
        validation = pd.DataFrame(rows)
        calibrated = validation[validation["calibration_clips"] > 0]
        best_rate = calibrated.groupby("learning_rate")["balanced_accuracy"].mean().idxmax()
        rates = [best_rate]
        print(f"Selected learning rate: {best_rate}")

results = pd.DataFrame(rows)
results.to_csv(REPORTS / "calibration_scores.csv", index=False)

test = results[results["split"] == "test"]
table = test.pivot(index="subject", columns="calibration_clips", values="balanced_accuracy")
means = 100 * table.mean()

print("\nMean balanced accuracy across test participants")
for count in (0, 4, 8):
    print(f"{count} calibration clips: {means[count]:.2f}%")

change = (table[8] - table[0]).round(10)
print(f"With 8 clips: {(change > 0).sum()} improved, "
      f"{(change == 0).sum()} tied, {(change < 0).sum()} declined.")

fig, ax = plt.subplots(figsize=(7, 4))
for _, person in table.iterrows():
    ax.plot([0, 4, 8], 100 * person.values, color="gray", alpha=0.35)
ax.plot([0, 4, 8], means.values, "o-", color="teal", lw=3, label="Average")
ax.set(xticks=[0, 4, 8], xlabel="Labeled practice clips per person",
       ylabel="Balanced accuracy (%)", title="Does practice help on later EEG recordings?")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "calibration_plot.png", dpi=160)
plt.close(fig)
print(f"Saved calibration_scores.csv and calibration_plot.png in {REPORTS}")