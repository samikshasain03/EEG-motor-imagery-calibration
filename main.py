from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf

SUBJECTS = list(range(1, 110))
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "physionet"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

for subject in SUBJECTS:
    files = eegbci.load_data(
        subjects=[subject],
        runs=[4, 8, 12],
        path=str(DATA_DIR),
        update_path=False,
    )

    recordings = [
        read_raw_edf(file, preload=True, verbose="ERROR")
        for file in files
    ]

    raw = concatenate_raws(recordings)
    eegbci.standardize(raw)
    raw.set_montage("colin27_1005", on_missing="ignore")
    raw.set_eeg_reference("average", projection=False)
    raw.filter(8, 30, verbose="ERROR")

    events, event_codes = mne.events_from_annotations(raw)
    print(f"Subject {subject}: {event_codes}")

    epochs = mne.Epochs(
        raw,
        events,
        event_id={
            "left_hand": event_codes["T1"],
            "right_hand": event_codes["T2"],
        },
        tmin=1,
        tmax=4,
        baseline=None,
        picks="eeg",
        preload=True,
        reject_by_annotation=True,
    )
    epochs.resample(160, npad="auto", verbose="ERROR")

    X = epochs.get_data().astype(np.float32)

    y = (epochs.events[:, -1] == event_codes["T2"]).astype(np.int64)

    output_file = OUTPUT_DIR / f"subject_{subject:03d}.npz"
    np.savez_compressed(output_file, X=X, y=y)

    print(f"Saved {output_file}")
    print(
        f"Clips: {X.shape}; "
        f"left-hand: {(y == 0).sum()}, right-hand: {(y == 1).sum()}"
    )

    # Draw just one clip, from the first participant.
    if subject == SUBJECTS[0]:
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

        for ax, channel in zip(axes, ["C3", "Cz", "C4"]):
            channel_index = epochs.ch_names.index(channel)
            signal = X[0, channel_index] * 1_000_000
            ax.plot(epochs.times, signal)
            ax.set_ylabel(f"{channel} (µV)")
            ax.grid(True)

        hand = "right" if y[0] == 1 else "left"
        fig.suptitle(f"Subject {subject}: first clip, imagined {hand} hand")
        axes[-1].set_xlabel("Time after cue (seconds)")
        fig.tight_layout()

        plot_file = REPORTS_DIR / "first_eeg_clip.png"
        fig.savefig(plot_file, dpi=150)
        print(f"Saved plot: {plot_file}")

        plt.show()
        plt.close(fig)