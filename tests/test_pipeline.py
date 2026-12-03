"""
Automated Test Suite for CardioDSP.
Verifies all signal processing, filtering, feature extraction, and ML pipelines.
"""

import unittest
import numpy as np
from pathlib import Path

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    load_real_ecg,
    get_ecg_preset_segment,
    generate_synthetic_ecg,
    DEFAULT_FS,
)
from src.noise_generator import (
    contaminate_signal,
    calculate_snr,
    calculate_snr_improvement,
)
from src.filters import (
    ecg_clean_pipeline,
    apply_zero_phase_bandpass,
    apply_notch_filter,
)
from src.feature_extractor import (
    detect_r_peaks,
    compute_hrv_features,
    extract_full_feature_vector,
)
from src.classifier import (
    rule_based_classify,
    ECGDecisionTreeClassifier,
    build_training_cohort,
)


class TestCardioDSPPipeline(unittest.TestCase):

    def test_real_ecg_loading(self):
        ecg, fs = load_real_ecg()
        self.assertEqual(fs, DEFAULT_FS)
        self.assertGreater(len(ecg), 10000)
        self.assertTrue(-5.0 < ecg.min() < 0.0)
        self.assertTrue(0.0 < ecg.max() < 5.0)

    def test_synthetic_ecg_generation(self):
        sig, t, fs = generate_synthetic_ecg(duration_sec=6.0, heart_rate=80, condition="normal")
        self.assertEqual(len(sig), int(6.0 * DEFAULT_FS))
        self.assertEqual(len(t), len(sig))
        self.assertFalse(np.isnan(sig).any())

    def test_noise_contamination_and_snr(self):
        sig, _, fs = generate_synthetic_ecg(duration_sec=8.0, heart_rate=72)
        noisy, noise = contaminate_signal(sig, fs=fs, baseline_amp=0.3, powerline_amp=0.2, emg_std=0.08)
        
        snr_clean = calculate_snr(sig, np.zeros_like(sig))
        self.assertGreater(snr_clean, 90.0)
        
        snr_noisy = calculate_snr(sig, noise)
        self.assertLess(snr_noisy, 15.0)

    def test_filter_pipeline_snr_improvement(self):
        sig, _, fs = generate_synthetic_ecg(duration_sec=10.0, heart_rate=72)
        noisy, noise = contaminate_signal(sig, fs=fs, baseline_amp=0.4, powerline_amp=0.2, emg_std=0.08)
        
        filtered, meta = ecg_clean_pipeline(noisy, fs=fs)
        self.assertEqual(len(filtered), len(noisy))
        
        snr_res = calculate_snr_improvement(sig, noisy, filtered)
        # Verify substantial SNR improvement (> 10 dB)
        self.assertGreater(snr_res["delta_snr_db"], 10.0)
        self.assertLess(snr_res["residual_rmse"], snr_res["initial_rmse"])

    def test_qrs_detection_and_hrv(self):
        # Generate 72 BPM -> approx 12 beats in 10 seconds
        sig, _, fs = generate_synthetic_ecg(duration_sec=10.0, heart_rate=72)
        filtered, _ = ecg_clean_pipeline(sig, fs=fs)
        
        r_peaks, integrated = detect_r_peaks(filtered, fs=fs)
        self.assertGreaterEqual(len(r_peaks), 10)
        self.assertLessEqual(len(r_peaks), 14)
        
        hrv = compute_hrv_features(r_peaks, fs=fs)
        self.assertTrue(68.0 <= hrv["bpm"] <= 76.0)
        self.assertGreater(hrv["rmssd_ms"], 0.0)

    def test_rule_based_classification(self):
        # 1. Normal
        normal_feat = {"Heart_Rate_BPM": 72.0, "RMSSD_ms": 25.0, "pNN50_pct": 5.0}
        res_normal = rule_based_classify(normal_feat)
        self.assertEqual(res_normal["prediction"], "Normal Sinus Rhythm")
        
        # 2. Tachycardia
        tachy_feat = {"Heart_Rate_BPM": 128.0, "RMSSD_ms": 20.0, "pNN50_pct": 0.0}
        res_tachy = rule_based_classify(tachy_feat)
        self.assertEqual(res_tachy["prediction"], "Sinus Tachycardia")
        
        # 3. Bradycardia
        brady_feat = {"Heart_Rate_BPM": 45.0, "RMSSD_ms": 30.0, "pNN50_pct": 0.0}
        res_brady = rule_based_classify(brady_feat)
        self.assertEqual(res_brady["prediction"], "Sinus Bradycardia")
        
        # 4. Arrhythmia
        arrhy_feat = {"Heart_Rate_BPM": 75.0, "RMSSD_ms": 110.0, "pNN50_pct": 40.0}
        res_arrhy = rule_based_classify(arrhy_feat)
        self.assertEqual(res_arrhy["prediction"], "Cardiac Arrhythmia")

    def test_decision_tree_ml_classifier(self):
        df_cohort = build_training_cohort(samples_per_class=10, fs=DEFAULT_FS, seed=42)
        clf = ECGDecisionTreeClassifier(max_depth=3, random_state=42)
        metrics = clf.train(df_cohort)
        
        self.assertGreater(metrics["train_acc"], 0.85)
        self.assertGreater(metrics["test_acc"], 0.75)
        
        # Test single prediction
        sample_feat = df_cohort.iloc[0].to_dict()
        pred = clf.predict_single(sample_feat)
        self.assertIn("predicted_class_name", pred)
        self.assertIn("confidence", pred)


if __name__ == "__main__":
    unittest.main()
