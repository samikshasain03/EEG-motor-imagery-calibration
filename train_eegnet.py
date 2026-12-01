from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


class EEGNet(nn.Module):
    def __init__(self, channels=64, samples=481):
        super().__init__()

        self.features = nn.Sequential(
            # Learn patterns that change over time
            nn.Conv2d(1, 8, kernel_size=(1, 63), padding=(0, 31), bias=False),
            nn.BatchNorm2d(8),

            # Learn how electrodes work together
            nn.Conv2d(8, 16, kernel_size=(channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),

            # Learn shorter patterns in the filtered signals
            nn.Conv2d(16, 16, kernel_size=(1, 15), padding=(0, 7),
                      groups=16, bias=False),
            nn.Conv2d(16, 16, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25),
        )

        with torch.no_grad():
            feature_count = self.features(
                torch.zeros(1, 1, channels, samples)
            ).numel()

        self.classifier = nn.Linear(feature_count, 2)

    def forward(self, x):
        x = x.unsqueeze(1)  # add the input-channel dimension
        x = self.features(x)
        return self.classifier(x.flatten(start_dim=1))


split = pd.read_csv(REPORTS_DIR / "participant_split.csv")
train_ids = split.loc[split["split"] == "train", "subject"].tolist()
validation_ids = split.loc[split["split"] == "validation", "subject"].tolist()
test_ids = split.loc[split["split"] == "test", "subject"].tolist()


def load_people(subject_ids):
    signals, labels = [], []
    for subject in subject_ids:
        file = DATA_DIR / f"subject_{subject:03d}.npz"
        with np.load(file) as data:
            signals.append(data["X"])
            labels.append(data["y"])
    return np.concatenate(signals), np.concatenate(labels)


X_train, y_train = load_people(train_ids)
X_validation, y_validation = load_people(validation_ids)

# Convert volts to microvolts, then normalize using training data only.
X_train = X_train * 1_000_000
channel_mean = X_train.mean(axis=(0, 2), keepdims=True)
channel_std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6

X_train = ((X_train - channel_mean) / channel_std).astype(np.float32)
X_validation = (
    (X_validation * 1_000_000 - channel_mean) / channel_std
).astype(np.float32)

train_data = TensorDataset(
    torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long)
)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

model = EEGNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
loss_function = nn.CrossEntropyLoss()

X_val_tensor = torch.tensor(X_validation, device=device)
y_val_tensor = torch.tensor(y_validation, dtype=torch.long, device=device)

best_loss = float("inf")
best_weights = None
patience = 0
history = []

for epoch in range(30):
    model.train()
    total_train_loss = 0

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        loss = loss_function(model(batch_X), batch_y)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item() * len(batch_y)

    model.eval()
    with torch.no_grad():
        validation_loss = loss_function(
            model(X_val_tensor), y_val_tensor
        ).item()

    train_loss = total_train_loss / len(train_data)
    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
    })

    print(
        f"Epoch {epoch + 1:02d}: "
        f"train loss={train_loss:.4f}, validation loss={validation_loss:.4f}"
    )

    if validation_loss < best_loss:
        best_loss = validation_loss
        best_weights = deepcopy(model.state_dict())
        patience = 0
    else:
        patience += 1
        if patience >= 6:
            print("Stopped early; validation loss stopped improving.")
            break

model.load_state_dict(best_weights)
model.eval()

test_rows = []
all_test_y, all_test_predictions = [], []

for subject in test_ids:
    X_person, y_person = load_people([subject])
    X_person = (
        (X_person * 1_000_000 - channel_mean) / channel_std
    ).astype(np.float32)

    with torch.no_grad():
        predictions = model(
            torch.tensor(X_person, device=device)
        ).argmax(dim=1).cpu().numpy()

    all_test_y.extend(y_person)
    all_test_predictions.extend(predictions)

    test_rows.append({
        "subject": subject,
        "accuracy": accuracy_score(y_person, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_person, predictions),
    })

print(
    f"EEGNet test accuracy: "
    f"{accuracy_score(all_test_y, all_test_predictions):.3f}"
)
print(
    f"EEGNet test balanced accuracy: "
    f"{balanced_accuracy_score(all_test_y, all_test_predictions):.3f}"
)

REPORTS_DIR.mkdir(exist_ok=True)
pd.DataFrame(test_rows).to_csv(
    REPORTS_DIR / "eegnet_subject_scores.csv", index=False
)
pd.DataFrame(history).to_csv(
    REPORTS_DIR / "eegnet_training_history.csv", index=False
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "channel_mean": channel_mean,
        "channel_std": channel_std,
    },
    REPORTS_DIR / "eegnet_model.pt",
)

print("Saved EEGNet results and model in the reports folder.")