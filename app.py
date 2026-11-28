import io
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import neurokit2 as nk
import pywt

from scipy.signal import find_peaks, welch
from scipy.stats import skew, kurtosis
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              IsolationForest, VotingClassifier)
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import (GroupKFold, StratifiedKFold, KFold,
                                     cross_val_score, cross_val_predict)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FS = 250
WINDOW_SEC = 10
ACTIVITIES = ["Sitting", "Walking", "Jogging", "Hand Biking", "Solving Maths"]
FEATURES = ["Mean_HR", "Mean_RR", "SDNN", "RMSSD", "NN50", "RR_CV",
            "RR_Skewness", "RR_Kurtosis", "Signal_Mean", "Signal_STD",
            "Signal_RMS", "Signal_Peak_to_Peak"]
ICONS = {"Sitting": "🪑", "Walking": "🚶", "Jogging": "🏃",
         "Hand Biking": "🚴", "Solving Maths": "🧠"}
PAGES = ["Overview", "Signal Explorer", "Feature Analysis", "Scalogram Viewer",
         "Prediction", "Clinical Insights", "Model Performance"]

st.set_page_config(page_title="ECG Human Activity Classification", page_icon="🫀", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1120;color:#e5e7eb}
[data-testid="stSidebar"]{background:#111827}
.block-container{max-width:1500px;padding-top:2rem}
h1,h2,h3{color:#f1f5f9}
[data-testid="stMetric"]{background:#172235;border:1px solid #2b3c52;padding:15px;border-radius:13px}
[data-testid="stMetricValue"]{color:#2dd4bf}
.step{background:#172235;border-radius:10px;padding:16px;color:#93c5fd;font-weight:600}
.src{color:#94a3b8;font-size:.85rem;letter-spacing:.04em}
</style>
""", unsafe_allow_html=True)


# ---------------- helpers ----------------
def style(fig, h=380):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10))
    return fig


def safe_slider(label, lo, hi, val, step=1):
    if hi <= lo:
        return lo
    return st.slider(label, lo, hi, min(val, hi), step)


def synthetic_ecg(activity="Walking", seconds=30, seed=8):
    """Simulated ECG-like signal for UI demonstration, not a real recording."""
    rng = np.random.default_rng(seed)
    bpm = {"Sitting": 68, "Walking": 92, "Jogging": 142, "Hand Biking": 118, "Solving Maths": 78}[activity]
    t = np.arange(seconds * FS) / FS
    signal = .02 * np.sin(2 * np.pi * .25 * t) + rng.normal(0, .015, len(t))
    beat = .4
    while beat < seconds:
        beat += max(.33, 60 / bpm + rng.normal(0, .04))
        signal += .10 * np.exp(-.5 * ((t - (beat - .18)) / .035) ** 2)
        signal -= .12 * np.exp(-.5 * ((t - (beat - .035)) / .012) ** 2)
        signal += 1.0 * np.exp(-.5 * ((t - beat) / .010) ** 2)
        signal -= .20 * np.exp(-.5 * ((t - (beat + .025)) / .014) ** 2)
        signal += .28 * np.exp(-.5 * ((t - (beat + .24)) / .06) ** 2)
    return signal


def load_signal_bytes(raw):
    """Read TSV / TXT / CSV. Skips headers and time/index columns, returns (signal, column_index)."""
    text = raw.decode("utf-8", errors="ignore")
    frame = pd.read_csv(io.StringIO(text), sep=r"[\s,;]+", header=None, engine="python", comment="#")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if frame.empty:
        raise ValueError("No numeric ECG data found in this file.")
    for c in frame.columns:
        v = frame[c].dropna().to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) < FS * 5:
            continue
        d = np.diff(v)
        if np.std(v) > 0 and (np.all(d >= 0) or np.all(d <= 0)):
            continue  # time / index column
        return v, int(c)
    raise ValueError("No ECG column with at least 5 seconds of data (250 Hz) found.")


def label_from_text(text):
    n = text.lower().replace("-", "_").replace(" ", "_").replace("\\", "/")
    for a in ACTIVITIES:
        if a.lower().replace(" ", "_") in n:
            return a
    for key, a in {"sit": "Sitting", "walk": "Walking", "jog": "Jogging", "bik": "Hand Biking",
                   "cycl": "Hand Biking", "math": "Solving Maths"}.items():
        if key in n:
            return a
    return None


def subject_of(text):
    m = re.search(r"subject[_\-]?\d+", text.lower())
    return m.group(0) if m else "unknown"


def analyse(signal):
    signal = np.asarray(signal, dtype=float)
    try:
        cleaned = nk.ecg_clean(signal, sampling_rate=FS)
        _, info = nk.ecg_peaks(cleaned, sampling_rate=FS)
        peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    except Exception:
        cleaned = signal
        centered = signal - np.median(signal)
        peaks, _ = find_peaks(centered, distance=int(FS * .30),
                              prominence=max(np.std(centered) * .45, 1e-5))
    rr = np.diff(peaks) * 1000 / FS
    rr = rr[(rr >= 300) & (rr <= 2000)]
    if len(rr) < 2:
        raise ValueError("Not enough reliable R-peaks detected. Try a cleaner ECG recording.")
    diff = np.diff(rr)
    features = {
        "Mean_HR": 60000 / np.mean(rr), "Mean_RR": np.mean(rr),
        "SDNN": np.std(rr, ddof=1), "RMSSD": np.sqrt(np.mean(diff ** 2)) if len(diff) else 0,
        "NN50": int(np.sum(np.abs(diff) > 50)), "RR_CV": np.std(rr) / np.mean(rr),
        "RR_Skewness": skew(rr) if len(rr) > 2 else 0,
        "RR_Kurtosis": kurtosis(rr) if len(rr) > 3 else 0,
        "Signal_Mean": np.mean(cleaned), "Signal_STD": np.std(cleaned),
        "Signal_RMS": np.sqrt(np.mean(cleaned ** 2)), "Signal_Peak_to_Peak": np.ptp(cleaned),
    }
    return features, cleaned, peaks, rr


@st.cache_data(show_spinner="Analysing ECG...")
def analyse_cached(signal):
    return analyse(signal)


@st.cache_data(show_spinner="Analysing windows...")
def window_table(signal):
    w = WINDOW_SEC * FS
    rows, starts = [], []
    for i in range(0, max(1, len(signal) - w + 1), w // 2):
        if len(rows) >= 120:
            break
        seg = signal[i:i + w]
        if len(seg) < FS * 5:
            continue
        try:
            f, _, _, _ = analyse(seg)
        except Exception:
            continue
        rows.append(f)
        starts.append(i / FS)
    return pd.DataFrame(rows), starts


def hrv_extras(rr):
    diff = np.diff(rr)
    out = {"pNN50 (%)": float(100 * np.mean(np.abs(diff) > 50)) if len(diff) else np.nan}
    sd1 = np.std(diff, ddof=1) / np.sqrt(2) if len(diff) > 2 else np.nan
    out["SD1 (ms)"] = sd1
    out["SD2 (ms)"] = np.sqrt(max(2 * np.std(rr, ddof=1) ** 2 - sd1 ** 2, 0)) if len(diff) > 2 else np.nan
    out["LF/HF (needs ~30 s+)"] = np.nan
    try:
        t = np.cumsum(rr) / 1000
        ti = np.arange(t[0], t[-1], .25)
        if len(ti) >= 16:
            ri = np.interp(ti, t, rr)
            ri = ri - ri.mean()
            f, p = welch(ri, fs=4, nperseg=min(len(ri), 128))
            df_ = f[1] - f[0]
            lf = p[(f >= .04) & (f < .15)].sum() * df_
            hf = p[(f >= .15) & (f < .40)].sum() * df_
            if hf > 0:
                out["LF/HF (needs ~30 s+)"] = lf / hf
    except Exception:
        pass
    return out


# ---------------- training data + models ----------------
@st.cache_data(show_spinner="Reading dataset folder...")
def build_dataset(folder):
    rows, skipped = [], []
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if not fn.lower().endswith((".tsv", ".txt", ".csv")):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, folder)
            label = label_from_text(rel)
            if label is None:
                skipped.append(rel + "  (no activity name in path)")
                continue
            try:
                with open(path, "rb") as fh:
                    sig, _ = load_signal_bytes(fh.read())
            except Exception as e:
                skipped.append(f"{rel}  ({e})")
                continue
            w = WINDOW_SEC * FS
            count = 0
            for i in range(0, max(1, len(sig) - w + 1), w):
                if count >= 40:
                    break
                seg = sig[i:i + w]
                if len(seg) < FS * 5:
                    continue
                try:
                    f, _, _, _ = analyse(seg)
                except Exception:
                    continue
                f["Activity"] = label
                f["Subject"] = subject_of(rel)
                rows.append(f)
                count += 1
    return pd.DataFrame(rows), skipped


@st.cache_data(show_spinner="Preparing demo training data...")
def demo_dataset():
    rows = []
    w = WINDOW_SEC * FS
    for act in ACTIVITIES:
        for seed in range(10):
            sig = synthetic_ecg(act, 40, seed=seed)
            for i in range(0, len(sig) - w + 1, w):
                f, _, _, _ = analyse(sig[i:i + w])
                f["Activity"] = act
                f["Subject"] = f"demo_{seed}"
                rows.append(f)
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Training models (first time only)...")
def train_all(folder):
    df, skipped = (build_dataset(folder) if folder else (pd.DataFrame(), []))
    demo = len(df) < 20 or df["Activity"].nunique() < 2
    if demo:
        df = demo_dataset()
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df["Activity"]
    groups = df["Subject"]

    if groups.nunique() >= 3:
        cv = GroupKFold(n_splits=min(5, groups.nunique()))
        cv_name = "subject-wise"
    else:
        mc = int(y.value_counts().min())
        if mc >= 2:
            cv = StratifiedKFold(n_splits=min(5, mc), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=3, shuffle=True, random_state=42)
        cv_name = "stratified"

    rf = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    svm = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
    models = {
        "Random Forest": rf,
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVM (RBF)": svm,
        "k-NN": knn,
        "Ensemble (soft voting)": VotingClassifier(
            [("rf", clone(rf)), ("svm", clone(svm)), ("knn", clone(knn))], voting="soft"),
    }
    scores = {n: float(cross_val_score(m, X, y, cv=cv, groups=groups).mean()) for n, m in models.items()}
    best_name = max(scores, key=scores.get)
    best = clone(models[best_name])

    ypred = cross_val_predict(clone(models[best_name]), X, y, cv=cv, groups=groups)
    classes = [a for a in ACTIVITIES if a in set(y)]
    cm = confusion_matrix(y, ypred, labels=classes)
    report = pd.DataFrame(classification_report(y, ypred, output_dict=True, zero_division=0)).T.round(3)

    best.fit(X, y)
    rf_full = clone(rf).fit(X, y)
    iso = IsolationForest(contamination=.05, random_state=42).fit(X)
    scaler = StandardScaler().fit(X)
    pca = PCA(2).fit(scaler.transform(X))
    coords = pca.transform(scaler.transform(X))
    pca_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Activity": y.values})
    if len(pca_df) > 1500:
        pca_df = pca_df.sample(1500, random_state=1)

    return dict(df=df, demo=demo, skipped=skipped, scores=scores, best_name=best_name, model=best,
                rf=rf_full, iso=iso, cm=cm, classes=classes, report=report, cv_name=cv_name,
                scaler=scaler, pca=pca, pca_df=pca_df, f1=float(report.loc["macro avg", "f1-score"]))


@st.cache_data(ttl=60, show_spinner=False)
def find_datasets():
    roots = [os.getcwd()] + [os.path.expanduser(p) for p in ("~/Projects", "~/Desktop", "~/Documents", "~/Downloads")]
    found = []
    for r in roots:
        if not os.path.isdir(r):
            continue
        base = r.rstrip(os.sep).count(os.sep)
        for dp, dn, _ in os.walk(r):
            dn[:] = [d for d in dn if not d.startswith(".") and d not in ("node_modules", "site-packages", "__pycache__", "Library")]
            if dp.count(os.sep) - base >= 5:
                dn[:] = []
                continue
            if any(re.match(r"subject[_\-]?\d+", d.lower()) for d in dn):
                if dp not in found:
                    found.append(dp)
                dn[:] = []
    return found


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("## 🫀 ECG HUMAN ACTIVITY CLASSIFICATION")
    st.caption("Human Activity Classification")
    st.markdown("**NAVIGATION**")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    st.subheader("ECG Dataset")
    up = st.file_uploader("Upload ECG recording", type=["tsv", "txt", "csv"])
    demo_act = None
    if up is None:
        if st.checkbox("Use demo signal"):
            demo_act = st.selectbox("Demo activity", ACTIVITIES)
    st.caption("Expected sampling frequency: 250 Hz")
    st.subheader("Training data")
    found = find_datasets()
    home = os.path.expanduser("~")
    opts = ["Simulated demo data"] + found
    choice = st.selectbox("Choose dataset", opts, index=1 if found else 0,
                          format_func=lambda p: p if p == opts[0] else "~/" + os.path.relpath(p, home))
    folder = "" if choice == opts[0] else choice
    if not found:
        st.caption("No dataset found automatically. Copy your dataset folder (with subject_01, subject_02...) into the project folder, then refresh the page.")
    with st.expander("Or paste a folder path"):
        manual = st.text_input("Folder path", value="")
    if manual.strip():
        folder = manual
folder = os.path.expanduser(folder.strip().strip("'\""))

signal, source, true_label = None, "No ECG file uploaded", None
if up is not None:
    try:
        signal, col = load_signal_bytes(up.getvalue())
        source, true_label = f"{up.name} (column {col + 1})", label_from_text(up.name)
    except Exception as e:
        st.sidebar.error(str(e))
elif demo_act:
    signal, source, true_label = synthetic_ecg(demo_act, 40), f"Simulated {demo_act} (demo)", demo_act

st.title("ECG-Based Human Activity Classification")
st.markdown(f'<div class="src">DATA SOURCE: {source}</div>', unsafe_allow_html=True)
st.divider()

# ---------------- Overview ----------------
FEATURE_INFO = {
    "Mean_HR": ("Average heart rate in beats per minute.", "60000 / mean RR interval",
                "Rises with physical effort. The strongest single clue for activity intensity."),
    "Mean_RR": ("Average time between two heartbeats (ms).", "mean of all R-R intervals",
                "Mirror image of heart rate: short RR means a fast heart."),
    "SDNN": ("Overall heart-rate variability (ms).", "standard deviation of the RR intervals",
             "High at rest, falls with exertion or mental stress."),
    "RMSSD": ("Beat-to-beat variability (ms), a marker of vagal (rest-and-digest) tone.",
              "square root of the mean squared difference of successive RR intervals",
              "Drops sharply when the vagal brake is released, as in exercise or stress."),
    "NN50": ("Number of successive beat pairs that differ by more than 50 ms.",
             "count of |RR(n+1) - RR(n)| > 50 ms",
             "Many at rest, few during exercise. The count grows with window length."),
    "RR_CV": ("Relative variability, independent of heart rate.", "SDNN / mean RR",
              "Lets you compare variability between slow and fast heart rates fairly."),
    "RR_Skewness": ("Asymmetry of the RR distribution.", "third standardised moment of RR",
                    "Away from 0 means occasional unusually long or short beats (breathing, ectopic beats, missed peaks)."),
    "RR_Kurtosis": ("How heavy the tails of the RR distribution are.", "excess kurtosis of RR",
                    "High means rare extreme intervals. Useful for spotting artefacts."),
    "Signal_Mean": ("Average amplitude of the cleaned ECG.", "mean of the cleaned signal",
                    "Reflects baseline drift, usually larger with movement."),
    "Signal_STD": ("Spread of the ECG amplitude.", "standard deviation of the cleaned signal",
                   "Rises with larger or noisier waveforms during motion."),
    "Signal_RMS": ("Overall signal energy.", "square root of the mean squared amplitude",
                   "Higher when the signal carries more energy (QRS strength plus motion noise)."),
    "Signal_Peak_to_Peak": ("Distance from the lowest to the highest point.", "max minus min of the cleaned signal",
                            "Large values can come from strong R-waves or from motion spikes."),
}
REF = {
    "Sitting": (60, 80, "The parasympathetic (vagal) system dominates: slow heart rate and the highest HRV.",
                "Little motion noise. P, QRS and T waves are clear."),
    "Walking": (85, 110, "Mild sympathetic increase and early vagal withdrawal: HR rises and HRV falls moderately.",
                "Rhythmic motion artefact at step frequency (about 2 Hz)."),
    "Jogging": (130, 170, "Strong sympathetic drive: high HR, short RR intervals and very low beat-to-beat variability.",
                "Heavy motion and muscle (EMG) noise."),
    "Hand Biking": (100, 140, "Arm-crank exercise uses less muscle mass than running, so HR sits between walking and jogging.",
                    "Arm movement adds baseline wander and EMG noise."),
    "Solving Maths": (70, 90, "Mental stress gives a small HR rise and reduced HRV with no body movement.",
                      "Clean signal, but the changes are subtle, so it is usually the hardest class to separate from sitting."),
}
STAGES = {
    "ECG Input": ("Reads the TSV/TXT/CSV file, finds the ECG column automatically and skips time or index columns.",
                  "Sampling rate is fixed at 250 Hz. At least 5 seconds are required.",
                  "A clean 1-D signal."),
    "Preprocessing": ("NeuroKit2 band-pass filtering removes baseline drift and high-frequency noise, then R-peaks are detected.",
                      "Without cleaning, drift and noise create false or missed beats and wrong features.",
                      "Cleaned ECG, R-peak positions and RR intervals (300-2000 ms kept)."),
    "Feature Extraction": ("12 numbers per window: heart-rate and HRV statistics plus signal-shape statistics.",
                           "Compact features let classical ML work with small datasets and stay explainable.",
                           "One feature row per 10-second window."),
    "Classification": ("Five models are trained: Random Forest, Gradient Boosting, SVM, k-NN and a soft-voting ensemble. The best one by cross-validation is used.",
                       "Each 10-second window gets an activity and a confidence. The final answer is the average over windows.",
                       "Predicted activity, probabilities and unusual-window flags."),
    "Evaluation": ("Cross-validation measures how well the model works on data it has not seen. With 3 or more subjects it holds out whole subjects.",
                   "Subject-wise testing shows whether the model works on new people, not just new windows of known people.",
                   "Accuracy, macro F1, confusion matrix and per-class report."),
}

if page == "Overview":
    st.header("Project Overview")
    c = st.columns(4)
    c[0].metric("Activity Classes", "05")
    c[1].metric("Sampling Rate", "250 Hz")
    c[2].metric("ML Models", "5")
    c[3].metric("ECG Features", "12")
    st.caption("Goal: recognise what a person is doing (sitting, walking, jogging, hand biking, solving maths) from the ECG alone.")

    ov_tabs = st.tabs(["📊 Live Snapshot", "🧭 Pipeline", "🫀 Activity Physiology", "📖 Feature Guide", "🏆 Results"])

    # ---- Tab 1: live snapshot ----
    with ov_tabs[0]:
        if signal is None:
            st.info("Upload a .tsv ECG file in the sidebar (or tick 'Use demo signal') to see a live analysis here.")
        else:
            f0 = None
            try:
                f0, c0, p0, r0 = analyse_cached(signal)
            except Exception as e:
                st.error(str(e))
            if f0 is not None:
                d0 = len(c0) / FS
                q = 100 * len(r0) / max(len(p0) - 1, 1)
                m = st.columns(5)
                m[0].metric("Duration", f"{d0:.1f} s")
                m[1].metric("R-peaks", f"{len(p0)}")
                m[2].metric("Heart rate", f"{f0['Mean_HR']:.0f} bpm")
                m[3].metric("SDNN / RMSSD", f"{f0['SDNN']:.0f} / {f0['RMSSD']:.0f} ms")
                m[4].metric("Signal quality", f"{q:.0f} %")
                n = min(len(c0), FS * 8)
                tt = np.arange(n) / FS
                fg = go.Figure(go.Scatter(x=tt, y=c0[:n], mode="lines", line=dict(color="#2dd4bf", width=1.5), name="ECG"))
                pk = p0[p0 < n]
                fg.add_trace(go.Scatter(x=pk / FS, y=c0[pk], mode="markers", marker=dict(color="#f43f5e", size=8), name="R-peaks"))
                fg.update_layout(title="First 8 seconds of the cleaned ECG", xaxis_title="Time (s)", yaxis_title="Amplitude")
                st.plotly_chart(style(fg, 320))
                fits = [a for a, (lo, hi, _, _) in REF.items() if lo <= f0["Mean_HR"] <= hi]
                if fits:
                    st.markdown("**What the heart rate suggests:** " + f"{f0['Mean_HR']:.0f} bpm is typical for " + ", ".join(fits) + ".")
                else:
                    st.markdown(f"**What the heart rate suggests:** {f0['Mean_HR']:.0f} bpm is outside the typical range of all five activities.")
                st.caption("Signal quality = share of detected beats that give a valid RR interval. Below about 80 % means the result may be unreliable.")

                if st.button("▶ Run AI prediction on this recording", key="ov_run"):
                    with st.spinner("Training models on first run, then predicting..."):
                        art = train_all(folder)
                        wf, starts = window_table(signal)
                    if wf.empty:
                        st.error("No analysable windows found in this recording.")
                    else:
                        Xw = wf[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
                        mdl = art["model"]
                        cl = list(mdl.classes_)
                        pr = mdl.predict_proba(Xw)
                        st.session_state["ov_res"] = dict(
                            src=source, cl=cl, mean=pr.mean(0), n=len(pr), model=art["best_name"], demo=art["demo"],
                            votes=pd.Series([cl[i] for i in pr.argmax(1)]).value_counts().to_dict())
                res = st.session_state.get("ov_res")
                if res and res["src"] == source:
                    order = np.argsort(res["mean"])[::-1]
                    final = res["cl"][order[0]]
                    top = res["mean"][order[0]]
                    second = res["cl"][order[1]] if len(order) > 1 else None
                    gap = top - (res["mean"][order[1]] if len(order) > 1 else 0)
                    if res["demo"]:
                        st.warning("The model was trained on simulated demo data. Set the training folder in the sidebar for real predictions.")
                    r1, r2 = st.columns([1, 2])
                    r1.metric("Predicted activity", f"{ICONS[final]} {final}")
                    r1.metric("Confidence", f"{top * 100:.1f} %")
                    fb = px.bar(x=res["cl"], y=res["mean"] * 100, labels={"x": "Activity", "y": "Probability (%)"},
                                title="Average probability over all windows")
                    r2.plotly_chart(style(fb, 300))
                    share = res["votes"].get(final, 0) / res["n"] * 100
                    msg = (f"The {res['model']} model analysed {res['n']} windows of {WINDOW_SEC} s. "
                           f"{share:.0f} % of them voted {final}. ")
                    if gap < 0.15 and second:
                        msg += f"This is a close call with {second}, so treat it with caution."
                    else:
                        msg += "The decision is clear: the next most likely activity is far behind."
                    st.info(msg)
                    if true_label:
                        (st.success if true_label == final else st.error)(
                            f"File name says {true_label}: {'match' if true_label == final else 'mismatch'}.")

    # ---- Tab 2: pipeline ----
    with ov_tabs[1]:
        stage = st.radio("Select a stage", list(STAGES), horizontal=True, key="ov_stage")
        what, why, out = STAGES[stage]
        a, b, c3 = st.columns(3)
        a.markdown(f"**What happens**\n\n{what}")
        b.markdown(f"**Why it matters**\n\n{why}")
        c3.markdown(f"**Output**\n\n{out}")
        if stage == "Preprocessing":
            if signal is None:
                st.info("Upload a file to see raw versus cleaned signal.")
            else:
                try:
                    _, cc, _, _ = analyse_cached(signal)
                    n = min(len(cc), FS * 5)
                    tt = np.arange(n) / FS
                    fg = go.Figure()
                    fg.add_trace(go.Scatter(x=tt, y=signal[:n], mode="lines", name="Raw", line=dict(color="#64748b", width=1)))
                    fg.add_trace(go.Scatter(x=tt, y=cc[:n], mode="lines", name="Cleaned", line=dict(color="#2dd4bf", width=1.5)))
                    fg.update_layout(title="Raw versus cleaned (first 5 s)", xaxis_title="Time (s)")
                    st.plotly_chart(style(fg, 320))
                except Exception as e:
                    st.error(str(e))
        elif stage == "Feature Extraction":
            st.dataframe(pd.DataFrame({"Feature": list(FEATURE_INFO), "Meaning": [v[0] for v in FEATURE_INFO.values()]}))

    # ---- Tab 3: activity physiology ----
    with ov_tabs[2]:
        act = st.selectbox("Choose an activity", ACTIVITIES, key="ov_act")
        lo, hi, why, noise = REF[act]
        k1, k2, k3 = st.columns(3)
        k1.metric("Typical heart rate", f"{lo}-{hi} bpm")
        k2.markdown(f"**Physiology**\n\n{why}")
        k3.markdown(f"**ECG signal character**\n\n{noise}")
        cl1, cl2 = st.columns(2)
        names = list(REF)
        fg = go.Figure(go.Bar(x=[REF[a][1] - REF[a][0] for a in names], y=names, base=[REF[a][0] for a in names],
                              orientation="h", marker_color=["#f43f5e" if a == act else "#2dd4bf" for a in names]))
        fg.update_layout(title="Typical heart-rate range by activity (bpm)", xaxis_title="bpm")
        cl1.plotly_chart(style(fg, 330))
        sim = synthetic_ecg(act, 8, seed=3)[:FS * 6]
        f2 = px.line(x=np.arange(len(sim)) / FS, y=sim, labels={"x": "Time (s)", "y": "Amplitude"},
                     title=f"Simulated {act} ECG (illustration only)")
        cl2.plotly_chart(style(f2, 330))
        st.caption("Ranges are approximate values for healthy adults. They shift with age, fitness and effort, which is why the models use many features, not heart rate alone.")

    # ---- Tab 4: feature guide ----
    with ov_tabs[3]:
        feat = st.selectbox("Choose a feature", FEATURES, key="ov_feat")
        meaning, formula, reading = FEATURE_INFO[feat]
        st.markdown(f"**In simple words:** {meaning}")
        st.markdown(f"**How it is computed:** {formula}")
        st.markdown(f"**What it shows:** {reading}")
        if signal is not None:
            try:
                fcur, _, _, _ = analyse_cached(signal)
                st.metric(f"{feat} of the current recording", f"{fcur[feat]:.4g}")
            except Exception:
                pass

    # ---- Tab 5: results ----
    with ov_tabs[4]:
        st.write("Cross-validated results of the trained models.")
        if st.button("Load model results", key="ov_load"):
            st.session_state["ov_art"] = True
        if st.session_state.get("ov_art"):
            with st.spinner("Training models (first time only)..."):
                art = train_all(folder)
            if art["demo"]:
                st.warning("Simulated demo data, so these scores are not real. Set the training folder in the sidebar.")
            classes = art["classes"]
            best = art["scores"][art["best_name"]]
            chance = 1 / max(len(classes), 1)
            m = st.columns(4)
            m[0].metric("Best model", art["best_name"].split(" (")[0])
            m[1].metric("CV accuracy", f"{best * 100:.1f} %")
            m[2].metric("Chance level", f"{chance * 100:.0f} %")
            m[3].metric("Macro F1", f"{art['f1'] * 100:.1f} %")
            sc = pd.Series(art["scores"]).sort_values() * 100
            f1 = px.bar(x=sc.values, y=sc.index, orientation="h", labels={"x": "CV accuracy (%)", "y": ""},
                        title="Model comparison")
            l, r = st.columns(2)
            l.plotly_chart(style(f1, 340))
            f2 = px.imshow(art["cm"], x=classes, y=classes, text_auto=True, color_continuous_scale="Blues",
                           labels=dict(x="Predicted", y="Actual"), title="Confusion matrix")
            r.plotly_chart(style(f2, 340))
            rep = art["report"].loc[classes]
            worst = rep["f1-score"].idxmin()
            bestc = rep["f1-score"].idxmax()
            cmx = art["cm"].copy()
            np.fill_diagonal(cmx, 0)
            notes = [f"The best model, {art['best_name']}, reaches {best * 100:.1f} % accuracy against {chance * 100:.0f} % for random guessing.",
                     f"Validation was {art['cv_name']}" + (": whole subjects are held out, so this estimates performance on new people." if art["cv_name"] == "subject-wise" else ": windows are split at random, so scores can be optimistic compared with new people."),
                     f"Easiest class: {bestc} (F1 {rep.loc[bestc, 'f1-score']:.2f}). Hardest class: {worst} (F1 {rep.loc[worst, 'f1-score']:.2f})."]
            if cmx.max() > 0:
                i, j = np.unravel_index(cmx.argmax(), cmx.shape)
                notes.append(f"Most common confusion: {classes[i]} predicted as {classes[j]} ({int(cmx[i, j])} windows). Their heart-rate patterns overlap.")
            st.markdown("**What the results show**")
            for t in notes:
                st.markdown("- " + t)
            st.caption("Open the Model Performance page for feature importance, the per-class report and the PCA feature map.")
        else:
            st.info("Click 'Load model results'. The first run takes up to a minute.")

    st.stop()



# ---------------- gate for other pages ----------------
if signal is None:
    st.info("Upload an ECG file in the sidebar to begin.")
    st.stop()
try:
    features, cleaned, peaks, rr = analyse_cached(signal)
except Exception as e:
    st.error(str(e))
    st.stop()
dur = len(cleaned) / FS

# ---------------- Signal Explorer ----------------
if page == "Signal Explorer":
    c = st.columns(4)
    c[0].metric("Duration", f"{dur:.1f} s")
    c[1].metric("R-peaks", f"{len(peaks)}")
    c[2].metric("Mean HR", f"{features['Mean_HR']:.0f} bpm")
    c[3].metric("SDNN", f"{features['SDNN']:.1f} ms")
    win = safe_slider("Window (seconds)", 3, min(30, int(dur)), min(10, int(dur)))
    start = safe_slider("Start (s)", 0, int(dur - win), 0)
    show_raw = st.checkbox("Overlay raw signal", value=False)
    a, b = int(start * FS), int((start + win) * FS)
    t = np.arange(len(cleaned)) / FS
    fig = go.Figure()
    if show_raw:
        fig.add_trace(go.Scatter(x=t[a:b], y=signal[a:b], mode="lines", name="Raw",
                                 line=dict(color="#64748b", width=1)))
    fig.add_trace(go.Scatter(x=t[a:b], y=cleaned[a:b], mode="lines", name="Cleaned ECG",
                             line=dict(color="#2dd4bf", width=1.5)))
    pk = peaks[(peaks >= a) & (peaks < b)]
    fig.add_trace(go.Scatter(x=t[pk], y=cleaned[pk], mode="markers", name="R-peaks",
                             marker=dict(color="#f43f5e", size=8)))
    fig.update_layout(xaxis_title="Time (s)", yaxis_title="Amplitude")
    st.plotly_chart(style(fig, 400))
    l, r = st.columns(2)
    pt = peaks[1:] / FS
    hr = 60 / np.diff(peaks / FS)
    ok = (hr > 30) & (hr < 220)
    f1 = px.line(x=pt[ok], y=hr[ok], labels={"x": "Time (s)", "y": "bpm"}, title="Instantaneous heart rate")
    l.plotly_chart(style(f1, 330))
    fr, pw = welch(cleaned, FS, nperseg=min(1024, len(cleaned)))
    m = fr <= 50
    f2 = px.line(x=fr[m], y=pw[m], log_y=True, labels={"x": "Frequency (Hz)", "y": "Power"},
                 title="Power spectrum")
    r.plotly_chart(style(f2, 330))

# ---------------- Feature Analysis ----------------
elif page == "Feature Analysis":
    art = train_all(folder)
    if art["demo"]:
        st.warning("Comparison uses simulated demo data. Set the training folder in the sidebar for real data.")
    extras = hrv_extras(rr)
    c = st.columns(4)
    c[0].metric("pNN50", f"{extras['pNN50 (%)']:.1f} %")
    c[1].metric("SD1", f"{extras['SD1 (ms)']:.1f} ms")
    c[2].metric("SD2", f"{extras['SD2 (ms)']:.1f} ms")
    lh = extras["LF/HF (needs ~30 s+)"]
    c[3].metric("LF/HF", "n/a" if np.isnan(lh) else f"{lh:.2f}")
    l, r = st.columns(2)
    f1 = px.scatter(x=rr[:-1], y=rr[1:], labels={"x": "RR(n) ms", "y": "RR(n+1) ms"}, title="Poincaré plot")
    f1.update_traces(marker=dict(color="#2dd4bf", size=7))
    l.plotly_chart(style(f1, 340))
    f2 = px.histogram(x=rr, nbins=20, labels={"x": "RR interval (ms)"}, title="RR distribution")
    r.plotly_chart(style(f2, 340))

    means = art["df"].groupby("Activity")[FEATURES].mean()
    cur = pd.Series(features)[FEATURES]
    allv = pd.concat([means, cur.to_frame("Current").T])
    norm = (allv - allv.min()) / (allv.max() - allv.min()).replace(0, 1)
    radar = go.Figure()
    for name, row in norm.iterrows():
        radar.add_trace(go.Scatterpolar(r=list(row.values) + [row.values[0]],
                                        theta=FEATURES + [FEATURES[0]], name=str(name),
                                        line=dict(width=4 if name == "Current" else 1.5)))
    radar.update_layout(title="Feature profile: current signal vs activity averages",
                        polar=dict(bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(style(radar, 520))

    feat = st.selectbox("Compare a feature across activities", FEATURES)
    fb = px.box(art["df"], x="Activity", y=feat, color="Activity", title=f"{feat} by activity")
    fb.add_hline(y=features[feat], line_dash="dash", line_color="#f43f5e", annotation_text="current")
    st.plotly_chart(style(fb, 380))
    st.dataframe(pd.DataFrame({"Value": features}).round(4))

# ---------------- Scalogram Viewer ----------------
elif page == "Scalogram Viewer":
    seg_len = 4
    start = safe_slider("Start (s)", 0, int(dur - seg_len), 0)
    cmap = st.selectbox("Colour map", ["Viridis", "Turbo", "Inferno", "Magma"])
    seg = cleaned[int(start * FS):int((start + seg_len) * FS)]
    scales = np.arange(1, 65)
    coef, freqs = pywt.cwt(seg, scales, "morl", sampling_period=1 / FS)
    mag = np.abs(coef)
    fig = go.Figure(go.Heatmap(z=mag, x=np.arange(len(seg)) / FS + start, y=freqs, colorscale=cmap))
    fig.update_layout(title="Wavelet scalogram (Morlet CWT)", xaxis_title="Time (s)",
                      yaxis_title="Frequency (Hz)", yaxis_type="log")
    st.plotly_chart(style(fig, 460))
    bands = {"0.5-5 Hz": (0.5, 5), "5-15 Hz": (5, 15), "15-40 Hz": (15, 40)}
    en = {k: float((mag[(freqs >= lo) & (freqs < hi)] ** 2).sum()) for k, (lo, hi) in bands.items()}
    tot = sum(en.values()) or 1
    fb = px.bar(x=list(en), y=[v / tot * 100 for v in en.values()],
                labels={"x": "Band", "y": "Energy (%)"}, title="Wavelet energy by band")
    st.plotly_chart(style(fb, 320))

# ---------------- Prediction ----------------
elif page == "Prediction":
    art = train_all(folder)
    if art["demo"]:
        st.warning("Model trained on simulated demo data. Set the training folder in the sidebar for real predictions.")
    wf, starts = window_table(signal)
    if wf.empty:
        st.error("No analysable windows found in this recording.")
        st.stop()
    Xw = wf[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    model = art["model"]
    classes = list(model.classes_)
    proba = model.predict_proba(Xw)
    pred = [classes[i] for i in proba.argmax(1)]
    conf = proba.max(1)
    mean_p = proba.mean(0)
    final = classes[int(mean_p.argmax())]
    outlier = art["iso"].predict(Xw) == -1

    c = st.columns(4)
    c[0].metric("Predicted activity", f"{ICONS[final]} {final}")
    c[1].metric("Confidence", f"{mean_p.max() * 100:.1f} %")
    c[2].metric("Windows analysed", f"{len(pred)}")
    c[3].metric("Unusual windows", f"{int(outlier.sum())}")
    st.caption(f"Model: {art['best_name']}  |  {WINDOW_SEC}-second windows, 50% overlap")
    if true_label:
        (st.success if true_label == final else st.error)(
            f"Label from file name: {true_label}  →  {'match' if true_label == final else 'mismatch'}")

    pdf = pd.DataFrame(proba, columns=classes, index=starts)
    f1 = px.area(pdf, labels={"index": "Time (s)", "value": "Probability", "variable": "Activity"},
                 title="Activity probability over time")
    st.plotly_chart(style(f1, 380))
    l, r = st.columns(2)
    f2 = px.bar(x=classes, y=mean_p * 100, labels={"x": "Activity", "y": "Probability (%)"},
                title="Overall probability")
    l.plotly_chart(style(f2, 320))
    votes = pd.Series(pred).value_counts()
    f3 = px.pie(names=votes.index, values=votes.values, title="Window votes", hole=.45)
    r.plotly_chart(style(f3, 320))
    table = pd.DataFrame({"Start (s)": starts, "Prediction": pred,
                          "Confidence (%)": (conf * 100).round(1), "Unusual": outlier})
    st.dataframe(table)
    st.download_button("Download predictions (CSV)", table.to_csv(index=False).encode(),
                       "predictions.csv", "text/csv")

# ---------------- Clinical Insights ----------------
elif page == "Clinical Insights":
    st.caption("Educational, screening-style interpretation of this recording. It is not a medical diagnosis or a medical device.")
    age = st.number_input("Age (years)", 5, 100, 25)
    hr = features["Mean_HR"]
    hrmax = 208 - 0.7 * age
    pct = 100 * hr / hrmax
    zone = next(n for lo, hi, n in [(0, 50, "Very light"), (50, 60, "Light"), (60, 70, "Moderate"),
                                    (70, 85, "Vigorous"), (85, 1000, "Near maximal")] if lo <= pct < hi)
    cat = "Low (<60)" if hr < 60 else ("Normal" if hr <= 100 else "High (>100)")
    c = st.columns(4)
    c[0].metric("Mean heart rate", f"{hr:.0f} bpm")
    c[1].metric("Resting-range category", cat)
    c[2].metric("% of max heart rate", f"{pct:.0f} %")
    c[3].metric("Exercise intensity", zone)
    st.caption(f"Estimated max heart rate {hrmax:.0f} bpm (Tanaka: 208 - 0.7 x age). The category uses resting limits (60-100 bpm), so it only applies if the person was sitting still.")
    g = go.Figure(go.Indicator(mode="gauge+number", value=hr, number={"suffix": " bpm"},
                               gauge={"axis": {"range": [30, 200]}, "bar": {"color": "#2dd4bf"},
                                      "steps": [{"range": [30, 60], "color": "#1e3a5f"},
                                                {"range": [60, 100], "color": "#14532d"},
                                                {"range": [100, 200], "color": "#7f1d1d"}]}))
    st.plotly_chart(style(g, 260))

    st.subheader("Heart rate variability (autonomic nervous system)")
    ex = hrv_extras(rr)

    def lvl(v, lo, hi):
        if v is None or np.isnan(v):
            return "n/a"
        return "Low" if v < lo else ("Typical" if v <= hi else "High")

    sd1, sd2 = ex["SD1 (ms)"], ex["SD2 (ms)"]
    ratio = sd1 / sd2 if (sd2 and not np.isnan(sd1) and not np.isnan(sd2)) else np.nan
    rows = [
        ("SDNN", f"{features['SDNN']:.1f} ms", lvl(features["SDNN"], 30, 100), "Overall variability. Mixes sympathetic and vagal influence."),
        ("RMSSD", f"{features['RMSSD']:.1f} ms", lvl(features["RMSSD"], 20, 60), "Beat-to-beat variability. Reflects vagal (rest-and-digest) activity."),
        ("pNN50", f"{ex['pNN50 (%)']:.1f} %", lvl(ex["pNN50 (%)"], 3, 30), "Share of beat pairs that differ by more than 50 ms."),
        ("SD1/SD2", "n/a" if np.isnan(ratio) else f"{ratio:.2f}", "n/a", "Poincare shape. Higher means more short-term (vagal) variability."),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Measure", "Value", "Level (resting reference)", "Meaning"]))
    st.caption("Levels are resting references for adults. Low HRV is normal during exercise or mental stress, so read it together with the activity.")
    lh = ex["LF/HF (needs ~30 s+)"]
    if not np.isnan(lh):
        bal = "vagal (rest) dominant" if lh < 1 else ("balanced" if lh <= 2 else "sympathetic (stress / exertion) dominant")
        st.markdown(f"**Autonomic balance (LF/HF = {lh:.2f}):** {bal}.")

    st.subheader("Rhythm screening")
    s_rr = pd.Series(rr)
    med = s_rr.rolling(5, center=True, min_periods=3).median()
    ect = ((s_rr - med).abs() / med) > 0.20
    n_ect = int(ect.sum())
    pct_ect = 100 * n_ect / max(len(s_rr), 1)
    cv = features["RR_CV"]
    q = 100 * len(rr) / max(len(peaks) - 1, 1)
    c = st.columns(4)
    c[0].metric("Possible premature beats", f"{n_ect} ({pct_ect:.1f} %)")
    c[1].metric("RR variation (CV)", f"{cv * 100:.1f} %")
    c[2].metric("Beats analysed", f"{len(s_rr)}")
    c[3].metric("Signal quality", f"{q:.0f} %")
    if pct_ect > 10 or cv > 0.20:
        st.warning("The beat-to-beat intervals look irregular. This can reflect a real rhythm irregularity (for example premature beats or atrial fibrillation), "
                   "but it is often caused by missed or false R-peak detection in noisy or moving recordings. Check the signal quality and, if it persists on clean resting recordings, ask a clinician.")
    else:
        st.success("The rhythm looks regular: few intervals deviate strongly from their neighbours.")

    st.subheader("Heart-rate timeline")
    pt = peaks[1:] / FS
    hrs = 60 / np.diff(peaks / FS)
    okm = (hrs > 30) & (hrs < 220)
    ft = px.line(x=pt[okm], y=hrs[okm], labels={"x": "Time (s)", "y": "Heart rate (bpm)"})
    ft.add_hrect(y0=60, y1=100, fillcolor="green", opacity=0.12, line_width=0, annotation_text="normal resting range")
    st.plotly_chart(style(ft, 340))

    st.subheader("Summary")
    for t in [f"Average heart rate {hr:.0f} bpm, about {pct:.0f} % of the estimated maximum for age {age}: {zone.lower()} intensity.",
              f"RMSSD {features['RMSSD']:.0f} ms and SDNN {features['SDNN']:.0f} ms: {lvl(features['RMSSD'], 20, 60).lower()} vagal activity at rest-reference levels.",
              f"{n_ect} possible premature beats out of {len(s_rr)} intervals; signal quality {q:.0f} %."]:
        st.markdown("- " + t)
    st.caption("For education only. A real clinical ECG assessment needs a 12-lead recording and a qualified clinician.")

# ---------------- Model Performance ----------------
elif page == "Model Performance":
    art = train_all(folder)
    if art["demo"]:
        st.warning("Using simulated demo data, so scores are not real. Set the training folder in the sidebar.")
    c = st.columns(4)
    c[0].metric("Best model", art["best_name"].split(" (")[0])
    c[1].metric("CV accuracy", f"{art['scores'][art['best_name']] * 100:.1f} %")
    c[2].metric("Macro F1", f"{art['f1'] * 100:.1f} %")
    c[3].metric("Training windows", f"{len(art['df'])}")
    st.caption(f"Validation: {art['cv_name']} cross-validation")
    sc = pd.Series(art["scores"]).sort_values() * 100
    f1 = px.bar(x=sc.values, y=sc.index, orientation="h",
                labels={"x": "CV accuracy (%)", "y": ""}, title="Model comparison")
    st.plotly_chart(style(f1, 330))
    l, r = st.columns(2)
    f2 = px.imshow(art["cm"], x=art["classes"], y=art["classes"], text_auto=True,
                   color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"),
                   title="Confusion matrix (cross-validated)")
    l.plotly_chart(style(f2, 420))
    imp = pd.Series(art["rf"].feature_importances_, index=FEATURES).sort_values()
    f3 = px.bar(x=imp.values, y=imp.index, orientation="h", title="Feature importance (Random Forest)",
                labels={"x": "Importance", "y": ""})
    r.plotly_chart(style(f3, 420))
    st.subheader("Per-class report")
    st.dataframe(art["report"])
    pc = art["pca_df"]
    f4 = px.scatter(pc, x="PC1", y="PC2", color="Activity", opacity=.6, title="Feature space (PCA)")
    wf, _ = window_table(signal)
    if not wf.empty:
        Xw = wf[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
        cur = art["pca"].transform(art["scaler"].transform(Xw))
        f4.add_trace(go.Scatter(x=cur[:, 0], y=cur[:, 1], mode="markers", name="Current signal",
                                marker=dict(symbol="star", size=14, color="#f43f5e")))
    st.plotly_chart(style(f4, 450))
    counts = art["df"]["Activity"].value_counts()
    f5 = px.bar(x=counts.index, y=counts.values, labels={"x": "Activity", "y": "Windows"},
                title="Training data per activity")
    st.plotly_chart(style(f5, 300))
    if art["skipped"]:
        with st.expander(f"{len(art['skipped'])} files skipped"):
            st.write("\n".join(art["skipped"][:50]))
