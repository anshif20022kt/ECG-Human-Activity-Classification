# ECG Human Activity Classification

An interactive dashboard that recognises what a person is doing (sitting, walking, jogging, hand biking or solving maths) from a single-lead ECG recording. It cleans the signal, detects heartbeats, measures heart rate and heart rate variability, classifies the activity with machine learning, and explains the result with simple clinical-style interpretation.

Live demo:https://ecg-human-activity-classification-gtj9h7vde7cfwwc7xxj2dt.streamlit.app

> This is a student project for education and demonstration. It is not a medical device and must not be used to diagnose or treat any condition.

## Screenshots

**Overview and live snapshot**

![Overview](docs/images/overview.png)

**Signal preprocessing: raw versus cleaned ECG**

![Preprocessing](Screenshot 2026-11-28 at 11.05.30 PM)

**Signal explorer**

![Signal explorer](docs/images/signal-explorer.png)

**Feature analysis**

![Feature analysis](docs/images/feature-analysis.png)

**Wavelet scalogram**

![Scalogram](docs/images/scalogram.png)

**Activity prediction**

![Prediction](docs/images/prediction.png)

**Clinical insights**

![Clinical insights](docs/images/clinical-insights.png)

**Model performance**

![Model performance](docs/images/model-performance.png)

## What the project is

The heart reacts to what the body is doing. During exercise the nervous system speeds the heart up and makes the beats more regular. At rest the heart is slower and its rhythm varies more from beat to beat. This project turns those patterns into numbers and teaches machine learning models to recognise the activity from them.

The input is a raw ECG file. The output is a predicted activity with a confidence, a heart rate and heart rate variability report, and a clear explanation of why.

## What it does

- Upload a `.tsv`, `.txt` or `.csv` ECG file. The app finds the ECG column itself and skips time or index columns.
- Cleans the signal and detects R-peaks, then shows raw versus cleaned ECG with the detected beats
- Predicts the activity in 10-second windows, with a probability for each activity, a final vote and a probability timeline. Predictions can be downloaded as CSV.
- Flags unusual windows with an anomaly detector
- Feature analysis: Poincaré plot, RR histogram, a radar chart comparing the current signal with each activity, and box plots per feature
- Wavelet scalogram viewer with energy by frequency band
- Clinical insights page: heart-rate category, percentage of maximum heart rate, exercise intensity zone, HRV table with meanings, rhythm screening and a heart-rate timeline
- Model performance page: five models compared, confusion matrix, per-class report, feature importance and a PCA map of the feature space
- Overview page with a live snapshot, a pipeline explainer, activity physiology, a feature guide and auto-written findings

## Project status

| Component | Status |
|-----------|--------|
| ECG upload, cleaning and R-peak detection | Built |
| 12-feature extraction (heart rate, HRV and signal statistics) | Built |
| Five-model comparison and subject-wise validation | Built |
| Window-based prediction, timeline and anomaly flags | Built |
| Wavelet scalogram viewer | Built |
| Clinical insights page | Built |
| Public demo on Streamlit Community Cloud | Built |
| CNN on scalogram images (for example MobileNetV2) | Planned |
| More subjects and a public benchmark dataset | Planned |
| Real-time streaming from a wearable | Planned |
| PDF report export | Planned |

## Dataset

- 3 subjects, 5 activities each: sitting, walking, jogging, hand biking and solving maths
- One ECG recording per subject and activity, stored as `data/subject_XX/<activity>/ECG.tsv`
- Sampling rate: 250 Hz
- The activity label is taken from the folder name and the subject from the subject folder
- Five small simulated files in `data/` (`synthetic_*.tsv`, made by `generate_synthetic_data.py`) are included for quick testing
- If no dataset is found, the app falls back to simulated training data and shows a warning

## Methods and techniques

**1. Signal preprocessing**
NeuroKit2 band-pass filtering removes baseline wander and high-frequency noise. R-peaks (the tall spikes of each heartbeat) are detected. If that step fails, a SciPy peak finder is used instead. RR intervals outside 300 to 2000 ms are discarded.

**2. Feature extraction (12 features per 10-second window)**

| Group | Features |
|-------|----------|
| Heart rate | Mean_HR, Mean_RR |
| Heart rate variability | SDNN, RMSSD, NN50, RR_CV |
| RR distribution shape | RR_Skewness, RR_Kurtosis |
| Signal shape | Signal_Mean, Signal_STD, Signal_RMS, Signal_Peak_to_Peak |

**3. Machine learning**
Five scikit-learn models are trained and compared: Random Forest, Gradient Boosting, SVM (RBF), k-Nearest Neighbours and a soft-voting ensemble. The model with the best cross-validated accuracy is used for prediction. An Isolation Forest flags windows that look unlike the training data.

**4. Validation**
With three or more subjects the app uses subject-wise cross-validation (GroupKFold). Whole subjects are held out, so the score estimates how the model performs on a new person, not just on new windows from a person it has already seen. Reported metrics are accuracy, macro F1, a confusion matrix and a per-class precision, recall and F1 report.

**5. Analytics**
- Heart rate variability: SDNN, RMSSD, pNN50, Poincaré SD1 and SD2, LF/HF ratio (Welch power spectrum)
- Frequency analysis: Welch power spectral density of the ECG
- Time-frequency analysis: Morlet continuous wavelet transform (scalogram) with energy in 0.5-5, 5-15 and 15-40 Hz bands
- Dimensionality reduction: PCA map of the feature space
- Model explainability: Random Forest feature importance

## Medical and scientific background

| Term | Meaning |
|------|---------|
| ECG | Recording of the heart's electrical activity |
| R-peak | The tallest spike of each heartbeat, used to time the beats |
| RR interval | Time between two R-peaks in milliseconds |
| Heart rate (bpm) | 60000 divided by the mean RR interval |
| HRV | Heart rate variability: how much the RR intervals change from beat to beat |
| SDNN | Standard deviation of RR intervals. Overall variability |
| RMSSD | Beat-to-beat variability. Reflects vagal (parasympathetic) activity |
| pNN50 | Percentage of beat pairs that differ by more than 50 ms |
| SD1, SD2 | Short-term and long-term variability from the Poincaré plot |
| LF/HF | Low to high frequency power ratio. A rough marker of sympathetic versus vagal balance |
| Sympathetic system | The "fight or flight" branch: raises heart rate, lowers variability |
| Parasympathetic (vagal) system | The "rest and digest" branch: slows the heart, raises variability |
| Maximum heart rate | Estimated as 208 - 0.7 x age (Tanaka formula) |

Why activities look different in the ECG: at rest the vagal system dominates, so heart rate is low and HRV is high. Walking and biking raise heart rate and lower HRV moderately. Jogging gives the highest heart rate and the lowest variability. Mental stress (solving maths) causes a small rise in heart rate and a drop in HRV without movement, which is why it is the hardest activity to tell apart from sitting.

## Results

The Model Performance page shows the model comparison, cross-validated accuracy against the 20 percent chance level for five classes, macro F1, the confusion matrix and the most important features (see the screenshot above). It also reports which activities the model confuses most often.

## Architecture

Streamlit interface -> NeuroKit2 and SciPy signal processing -> 12 features per window -> scikit-learn models (cached after the first training) -> Plotly charts -> deployed on Streamlit Community Cloud from this repository

## Run it on your computer

Use one terminal.

```bash
git clone https://github.com/anshif20022kt/ECG-Human-Activity-Classification.git
cd ECG-Human-Activity-Classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, upload a file such as `data/subject_01/jogging/ECG.tsv`, and in the sidebar choose the `data` folder as the training dataset.

## Limitations

- Only three subjects, so results show the method works but are not proof of general accuracy
- The sampling rate is fixed at 250 Hz and a single ECG lead is used
- Heart-rate features alone cannot cleanly separate sitting from mental stress
- Rhythm screening can be fooled by motion noise and missed R-peaks
- The clinical insights page is educational and is not a diagnosis

## Tech stack

Python, Streamlit, NumPy, pandas, SciPy, NeuroKit2, PyWavelets, scikit-learn, Plotly, Streamlit Community Cloud

## Author

Muhammed Anshif KT https://www.linkedin.com/in/muhammedanshifkt/
