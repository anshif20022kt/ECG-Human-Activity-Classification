import numpy as np
from pathlib import Path

# Dataset configuration
BASE = Path("data")
FS = 250
DURATION = 30
SUBJECTS = 3

ACTIVITIES = {
    "sitting": 72,
    "walking": 100,
    "jogging": 140,
    "hand_biking": 115,
    "solving_maths": 82,
}

rng = np.random.default_rng(42)


def generate_ecg(heart_rate, duration=30):
    n = FS * duration
    t = np.arange(n) / FS

    signal = np.zeros(n)

    # Generate variable heartbeat intervals
    mean_rr = 60 / heart_rate
    beat_times = []
    current_time = 0.5

    while current_time < duration:
        beat_times.append(current_time)
        current_time += mean_rr + rng.normal(0, 0.025)

    # Synthetic P-QRS-T waveform
    for beat in beat_times:
        signal += 0.12 * np.exp(
            -((t - (beat - 0.20)) / 0.045) ** 2
        )

        signal -= 0.12 * np.exp(
            -((t - (beat - 0.035)) / 0.012) ** 2
        )

        signal += 1.0 * np.exp(
            -((t - beat) / 0.010) ** 2
        )

        signal -= 0.25 * np.exp(
            -((t - (beat + 0.035)) / 0.015) ** 2
        )

        signal += 0.30 * np.exp(
            -((t - (beat + 0.28)) / 0.075) ** 2
        )

    # Baseline drift and noise
    signal += 0.025 * np.sin(2 * np.pi * 0.3 * t)
    signal += rng.normal(0, 0.015, n)

    return signal


for subject in range(1, SUBJECTS + 1):

    for activity, base_hr in ACTIVITIES.items():

        folder = (
            BASE
            / f"subject_{subject:02d}"
            / activity
        )

        folder.mkdir(parents=True, exist_ok=True)

        # Small variation between subjects
        heart_rate = base_hr + rng.normal(0, 3)

        ecg = generate_ecg(heart_rate)

        # Save as headerless, single-column TSV
        output = folder / "ECG.tsv"

        np.savetxt(
            output,
            ecg,
            delimiter="\t",
            fmt="%.8f"
        )

        print(f"Created: {output}")

        # Also create convenient upload files
        if subject == 1:
            upload_file = BASE / f"synthetic_{activity}.tsv"

            np.savetxt(
                upload_file,
                ecg,
                delimiter="\t",
                fmt="%.8f"
            )

print("\n================================")
print("SYNTHETIC DATASET GENERATED")
print("================================")
print(f"Sampling frequency: {FS} Hz")
print(f"Duration: {DURATION} seconds")
print(f"Subjects: {SUBJECTS}")
print(f"Activities: {len(ACTIVITIES)}")
print("Total recordings:", SUBJECTS * len(ACTIVITIES))
print("\nDataset location:", BASE.resolve())
