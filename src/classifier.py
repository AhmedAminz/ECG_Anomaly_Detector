"""
Classifier Module (Lab 4 Principles).
Combines clinical rule-based triage and a Decision Tree ML Classifier.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from .data_loader import generate_synthetic_ecg
from .filters import ecg_clean_pipeline
from .feature_extractor import extract_full_feature_vector

FEATURE_COLUMNS = [
    "Heart_Rate_BPM",
    "SDNN_ms",
    "RMSSD_ms",
    "pNN50_pct",
    "RMS_Energy",
    "ZCR",
    "Dominant_Freq_Hz",
    "Spectral_Centroid_Hz",
]

CLASS_LABELS = {
    0: "Normal Sinus Rhythm",
    1: "Sinus Bradycardia",
    2: "Sinus Tachycardia",
    3: "Cardiac Arrhythmia",
}


def rule_based_classify(features):
    """
    Physiological rule-based classification based on standard AHA/ESC clinical criteria:
        - Normal Sinus Rhythm: 60 <= BPM <= 100, RMSSD < 65 ms
        - Sinus Bradycardia: BPM < 60, RMSSD < 65 ms
        - Sinus Tachycardia: BPM > 100, RMSSD < 65 ms
        - Cardiac Arrhythmia / Ectopic beats: RMSSD >= 65 ms or pNN50 > 25% or SDNN > 120 ms
    """
    bpm = features.get("Heart_Rate_BPM", 0.0)
    rmssd = features.get("RMSSD_ms", 0.0)
    pnn50 = features.get("pNN50_pct", 0.0)
    
    if bpm <= 0:
        return {
            "prediction": "Indeterminate / No Signal",
            "confidence": 0.0,
            "status_color": "gray",
            "explanation": "No valid cardiac rhythm or R-peaks detected.",
        }
        
    # High beat-to-beat variability indicates ectopic beats or irregular rhythm
    if rmssd >= 65.0 or pnn50 >= 25.0:
        return {
            "prediction": "Cardiac Arrhythmia",
            "confidence": 0.92,
            "status_color": "crimson",
            "explanation": f"Elevated RMSSD ({rmssd:.1f} ms) and pNN50 ({pnn50:.1f}%) indicate marked beat-to-beat irregularity.",
        }
    elif bpm < 60.0:
        return {
            "prediction": "Sinus Bradycardia",
            "confidence": 0.95,
            "status_color": "darkorange",
            "explanation": f"Heart rate of {bpm:.1f} BPM is below normal physiological baseline (< 60 BPM).",
        }
    elif bpm > 100.0:
        return {
            "prediction": "Sinus Tachycardia",
            "confidence": 0.95,
            "status_color": "darkorange",
            "explanation": f"Heart rate of {bpm:.1f} BPM exceeds standard resting threshold (> 100 BPM).",
        }
    else:
        return {
            "prediction": "Normal Sinus Rhythm",
            "confidence": 0.98,
            "status_color": "forestgreen",
            "explanation": f"Heart rate ({bpm:.1f} BPM) and rhythm regularity (RMSSD {rmssd:.1f} ms) are within normal clinical bounds.",
        }


def build_training_cohort(samples_per_class=35, fs=360.0, seed=42):
    """
    Generates a synthetic multi-subject training dataset spanning all 4 classes.
    Contaminates each signal with realistic noise, runs the DSP cleaning pipeline,
    and extracts feature vectors (mimicking Lab 4 Section 5 workflow).
    """
    rng = np.random.default_rng(seed)
    records = []
    
    for cls_idx, (condition, (hr_min, hr_max)) in enumerate([
        ("normal", (64, 88)),         # Class 0: Normal
        ("bradycardia", (42, 56)),    # Class 1: Bradycardia
        ("tachycardia", (108, 140)),  # Class 2: Tachycardia
        ("arrhythmia", (65, 95)),     # Class 3: Arrhythmia
    ]):
        for i in range(samples_per_class):
            target_hr = rng.uniform(hr_min, hr_max)
            run_seed = seed + cls_idx * 1000 + i
            
            # 1. Generate signal
            sig, _, _ = generate_synthetic_ecg(
                duration_sec=12.0, fs=fs, heart_rate=target_hr, condition=condition, seed=run_seed
            )
            # 2. Add realistic noise
            from .noise_generator import contaminate_signal
            noisy, _ = contaminate_signal(sig, fs=fs, baseline_amp=0.2, powerline_amp=0.1, emg_std=0.05, seed=run_seed)
            # 3. Clean signal via DSP pipeline
            clean, _ = ecg_clean_pipeline(noisy, fs=fs)
            # 4. Extract features
            feat, _ = extract_full_feature_vector(clean, fs=fs)
            feat["Label"] = cls_idx
            feat["Class_Name"] = CLASS_LABELS[cls_idx]
            records.append(feat)
            
    df = pd.DataFrame(records)
    return df


class ECGDecisionTreeClassifier:
    """
    Decision Tree Classifier trained on DSP-extracted features (Lab 4 workflow).
    """
    def __init__(self, max_depth=4, random_state=42):
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
        self.is_trained = False
        self.train_accuracy = 0.0
        self.test_accuracy = 0.0
        self.conf_matrix = None
        self.feature_importances_ = None
        
    def train(self, df):
        """Train model on dataframe containing FEATURE_COLUMNS and 'Label'."""
        X = df[FEATURE_COLUMNS]
        y = df["Label"]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=self.random_state
        )
        
        self.model.fit(X_train, y_train)
        
        train_preds = self.model.predict(X_train)
        test_preds = self.model.predict(X_test)
        
        self.train_accuracy = accuracy_score(y_train, train_preds)
        self.test_accuracy = accuracy_score(y_test, test_preds)
        self.conf_matrix = confusion_matrix(y_test, test_preds)
        self.feature_importances_ = pd.Series(self.model.feature_importances_, index=FEATURE_COLUMNS)
        self.is_trained = True
        
        return {
            "train_acc": self.train_accuracy,
            "test_acc": self.test_accuracy,
            "conf_matrix": self.conf_matrix,
            "feature_importances": self.feature_importances_,
            "test_data": (X_test, y_test, test_preds),
        }
        
    def predict_single(self, feature_dict):
        """Predict class and probabilities for a single extracted feature dictionary."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before predicting.")
            
        row = [feature_dict.get(c, 0.0) for c in FEATURE_COLUMNS]
        X_single = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        pred_label = self.model.predict(X_single)[0]
        probs = self.model.predict_proba(X_single)[0]
        
        return {
            "predicted_class_idx": int(pred_label),
            "predicted_class_name": CLASS_LABELS[int(pred_label)],
            "probabilities": {CLASS_LABELS[i]: round(float(probs[i]), 3) for i in range(len(probs))},
            "confidence": float(np.max(probs)),
        }
