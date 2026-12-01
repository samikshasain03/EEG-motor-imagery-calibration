from pathlib import Path

import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

files = sorted(DATA_DIR.glob("subject_*.npz"))
subjects = np.array([int(f.stem.split("_")[1]) for f in files])

if len(subjects) != 109:
    raise ValueError(f"Expected 109 participant files, found {len(subjects)}")

# Repeatable participant split: 76 train, 16 validation, 17 final test.
rng = np.random.default_rng(42)
shuffled = rng.permutation(subjects)
train_subjects = sorted(shuffled[:76])
validation_subjects = sorted(shuffled[76:92])
test_subjects = sorted(shuffled[92:])

split_rows = []
for split_name, people in [
    ("train", train_subjects),
    ("validation", validation_subjects),
    ("test", test_subjects),
]:
    split_rows.extend(
        {"split": split_name, "subject": int(subject)}
        for subject in people
    )

pd.DataFrame(split_rows).to_csv(
    REPORTS_DIR / "participant_split.csv", index=False
)

def load_people(people):
    signals, labels = [], []
    for subject in people:
        file = DATA_DIR / f"subject_{subject:03d}.npz"
        with np.load(file) as data:
            signals.append(data["X"])
            labels.append(data["y"])
    return np.concatenate(signals), np.concatenate(labels)

X_train, y_train = load_people(train_subjects)

model = make_pipeline(
    CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False),
    StandardScaler(),
    LinearDiscriminantAnalysis(),
)
model.fit(X_train, y_train)

rows = []
for split_name, people in [
    ("validation", validation_subjects),
    ("test", test_subjects),
]:
    X, y = load_people(people)
    predictions = model.predict(X)

    print(
        f"{split_name.title()} overall — "
        f"accuracy: {accuracy_score(y, predictions):.3f}, "
        f"balanced accuracy: {balanced_accuracy_score(y, predictions):.3f}"
    )

    for subject in people:
        X_person, y_person = load_people([subject])
        person_predictions = model.predict(X_person)
        rows.append({
            "split": split_name,
            "subject": int(subject),
            "accuracy": accuracy_score(y_person, person_predictions),
            "balanced_accuracy": balanced_accuracy_score(
                y_person, person_predictions
            ),
        })

pd.DataFrame(rows).to_csv(
    REPORTS_DIR / "csp_subject_scores.csv", index=False
)
print(f"Saved split and participant scores in: {REPORTS_DIR}")