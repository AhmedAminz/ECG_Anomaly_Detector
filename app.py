"""
CardioDSP: Streamlit Interactive Web Application.
Biomedical ECG Denoising, R-Peak Detection, and Arrhythmia Screening.
Built upon DSP Lab 1 (Signals), Lab 2 (Sampling & Noise), Lab 3 (Digital Filters), and Lab 4 (Time-Frequency Features).
"""

import sys
from pathlib import Path
import io

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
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
    calculate_snr_improvement,
)
from src.filters import (
    ecg_clean_pipeline,
    compute_filter_frequency_response,
)
from src.feature_extractor import (
    extract_full_feature_vector,
)
from src.classifier import (
    rule_based_classify,
    ECGDecisionTreeClassifier,
    build_training_cohort,
    FEATURE_COLUMNS,
    CLASS_LABELS,
)

# Page configuration
st.set_page_config(
    page_title="CardioDSP - ECG Anomaly Screener",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px 16px;
        border-left: 4px solid #1f77b4;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .badge-normal {
        background-color: #d4edda;
        color: #155724;
        padding: 6px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 6px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-danger {
        background-color: #f8d7da;
        color: #721c24;
        padding: 6px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def synthesize_heartbeat_audio(r_peaks, total_duration_sec, fs=DEFAULT_FS):
    """
    Synthesize an audible heart monitor beep track (880 Hz tone at each R-peak).
    Returns WAV bytes for st.audio playback.
    """
    audio_fs = 8000
    total_audio_samples = int(total_duration_sec * audio_fs)
    audio = np.zeros(total_audio_samples, dtype=np.float32)
    
    # 50 ms beep tone at 880 Hz (musical A5)
    beep_len = int(0.045 * audio_fs)
    t_beep = np.arange(beep_len) / audio_fs
    beep_wave = np.sin(2 * np.pi * 880.0 * t_beep) * np.exp(-t_beep / 0.015)
    
    for rp in r_peaks:
        t_sec = rp / fs
        idx_audio = int(t_sec * audio_fs)
        if idx_audio + beep_len < total_audio_samples:
            audio[idx_audio : idx_audio + beep_len] += beep_wave * 0.75
            
    audio = np.clip(audio, -1.0, 1.0)
    int_audio = (audio * 32767).astype(np.int16)
    
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(audio_fs)
        wav_file.writeframes(int_audio.tobytes())
    return buf.getvalue()


# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.title("🫀 CardioDSP Controls")
st.sidebar.markdown("**Biomedical Signal Processing Suite**")

# Section 1: Signal Source
st.sidebar.subheader("1. Signal Source")
source_mode = st.sidebar.selectbox(
    "Select ECG Record",
    [
        "Normal Sinus Rhythm (Real MIT-BIH)",
        "Ventricular Arrhythmia (Real MIT-BIH)",
        "Sinus Normal (Synthetic, 72 BPM)",
        "Sinus Bradycardia (Synthetic, 48 BPM)",
        "Sinus Tachycardia (Synthetic, 125 BPM)",
        "Cardiac Arrhythmia / PVCs (Synthetic)",
    ],
)

duration_sec = st.sidebar.slider("Signal Duration (seconds)", min_value=4.0, max_value=20.0, value=8.0, step=1.0)

# Section 2: Noise Contamination (Lab 2)
with st.sidebar.expander("2. Noise Injection (Lab 2)", expanded=True):
    st.markdown("*Simulate realistic clinical noise artifacts:*")
    add_noise = st.checkbox("Enable Noise Contamination", value=True)
    baseline_amp = st.slider("Baseline Wander (<0.5 Hz)", 0.0, 1.0, 0.35, 0.05) if add_noise else 0.0
    powerline_amp = st.slider("Powerline Hum (50/60 Hz)", 0.0, 0.5, 0.15, 0.05) if add_noise else 0.0
    powerline_freq = st.selectbox("Powerline Grid Frequency", [50.0, 60.0], index=0) if add_noise else 50.0
    emg_noise = st.slider("EMG Muscle Noise (AWGN)", 0.0, 0.3, 0.08, 0.02) if add_noise else 0.0
    motion_artifact = st.checkbox("Inject Transient Motion Artifact", value=False) if add_noise else False

# Section 3: Digital Filter Controls (Lab 3)
with st.sidebar.expander("3. Digital Filters (Lab 3)", expanded=True):
    st.markdown("*Configure Zero-Phase Butterworth & Notch Filters:*")
    use_bp = st.checkbox("Enable Butterworth Bandpass", value=True)
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        lowcut = st.number_input("Low Cut (Hz)", min_value=0.05, max_value=2.0, value=0.5, step=0.1)
    with col_f2:
        highcut = st.number_input("High Cut (Hz)", min_value=15.0, max_value=90.0, value=45.0, step=5.0)
    bp_order = st.slider("Filter Order", min_value=1, max_value=6, value=3)
    
    use_notch = st.checkbox("Enable IIR Notch Filter", value=True)
    notch_freq = st.selectbox("Notch Center Frequency (Hz)", [50.0, 60.0], index=0 if powerline_freq == 50.0 else 1)
    notch_q = st.slider("Notch Quality Factor (Q)", min_value=10.0, max_value=60.0, value=30.0, step=5.0)


# ---------------- DATA GENERATION & PROCESSING ----------------

# 1. Fetch / Generate Base Signal
if "Real" in source_mode:
    preset_key = "Normal Sinus Rhythm (Real)" if "Normal" in source_mode else "Ventricular Arrhythmia (Real)"
    raw_clean, time_axis, fs = get_ecg_preset_segment(preset_key, duration_sec=duration_sec)
else:
    if "Bradycardia" in source_mode:
        raw_clean, time_axis, fs = generate_synthetic_ecg(duration_sec=duration_sec, heart_rate=48, condition="normal")
    elif "Tachycardia" in source_mode:
        raw_clean, time_axis, fs = generate_synthetic_ecg(duration_sec=duration_sec, heart_rate=125, condition="normal")
    elif "Arrhythmia" in source_mode:
        raw_clean, time_axis, fs = generate_synthetic_ecg(duration_sec=duration_sec, heart_rate=75, condition="arrhythmia")
    else:
        raw_clean, time_axis, fs = generate_synthetic_ecg(duration_sec=duration_sec, heart_rate=72, condition="normal")

# 2. Contaminate Signal (Lab 2)
if add_noise:
    noisy_signal, total_noise = contaminate_signal(
        raw_clean, fs=fs,
        baseline_amp=baseline_amp, baseline_freq=0.25,
        powerline_amp=powerline_amp, powerline_freq=powerline_freq,
        emg_std=emg_noise,
        include_motion=motion_artifact,
        seed=42
    )
else:
    noisy_signal = raw_clean.copy()
    total_noise = np.zeros_like(raw_clean)

# 3. Filter Signal (Lab 3)
filtered_signal, filter_meta = ecg_clean_pipeline(
    noisy_signal, fs=fs,
    use_bandpass=use_bp, lowcut=lowcut, highcut=highcut, bp_order=bp_order,
    use_notch=use_notch, notch_freq=notch_freq, notch_q=notch_q
)

# 4. Extract Features & R-Peaks (Lab 4)
features, feat_meta = extract_full_feature_vector(filtered_signal, fs=fs)
r_peaks = feat_meta["r_peaks"]
hrv = feat_meta["hrv"]

# 5. Evaluate SNR Improvement (Lab 2)
snr_metrics = calculate_snr_improvement(raw_clean, noisy_signal, filtered_signal)

# 6. Clinical & Rule-based Diagnostic
diag_result = rule_based_classify(features)


# ---------------- DASHBOARD HEADER & KPI METRICS ----------------

st.title("🫀 CardioDSP: Biomedical ECG Denoising & Screener")
st.markdown(
    "An interactive university project connecting **Sampling & Noise Analysis** (Lab 2), "
    "**Digital Filtering** (Lab 3), and **Time-Frequency Feature Extraction & ML** (Lab 4)."
)

# Top Banner: Diagnostic Status + Key Metrics
col_diag, col_m1, col_m2, col_m3, col_m4 = st.columns([2.5, 1.3, 1.3, 1.3, 1.3])

with col_diag:
    st.markdown("##### Diagnostic Triage")
    pred_label = diag_result["prediction"]
    badge_class = "badge-normal" if "Normal" in pred_label else ("badge-warning" if "Brady" in pred_label or "Tachy" in pred_label else "badge-danger")
    st.markdown(f'<div class="{badge_class}">🩺 {pred_label}</div>', unsafe_allow_html=True)
    st.caption(diag_result["explanation"])

with col_m1:
    st.metric(
        label="Heart Rate",
        value=f"{features['Heart_Rate_BPM']} BPM",
        delta="Normal range 60-100" if 60 <= features['Heart_Rate_BPM'] <= 100 else "Abnormal",
        delta_color="normal" if 60 <= features['Heart_Rate_BPM'] <= 100 else "inverse"
    )

with col_m2:
    st.metric(
        label="RMSSD (HRV)",
        value=f"{features['RMSSD_ms']} ms",
        delta="Stable" if features['RMSSD_ms'] < 65 else "High Irregularity",
        delta_color="normal" if features['RMSSD_ms'] < 65 else "inverse"
    )

with col_m3:
    delta_snr = snr_metrics["delta_snr_db"]
    st.metric(
        label="SNR Gain",
        value=f"{delta_snr:+.2f} dB",
        delta=f"Clean: {snr_metrics['snr_filtered_db']:.1f} dB",
    )

with col_m4:
    st.metric(
        label="Detected Beats",
        value=f"{hrv['num_beats']} QRS",
        delta=f"pNN50: {features['pNN50_pct']}%"
    )

# Acoustic Sonification Preview
col_audio1, col_audio2 = st.columns([1, 4])
with col_audio1:
    st.markdown("🔊 **Heartbeat Sonification:**")
with col_audio2:
    if len(r_peaks) > 0:
        audio_bytes = synthesize_heartbeat_audio(r_peaks, duration_sec, fs=fs)
        st.audio(audio_bytes, format="audio/wav")
    else:
        st.info("No R-peaks detected to play.")


# ---------------- TABS INTERFACE ----------------

tab_wave, tab_filter, tab_hrv, tab_ml, tab_docs = st.tabs([
    "📈 1. Waveforms & R-Peaks",
    "🎛️ 2. Filter & Spectrum (Lab 3)",
    "📊 3. HRV & Features (Lab 4)",
    "🤖 4. ML Classifier (Lab 4)",
    "📚 5. Lab Foundations Guide",
])

# ----- TAB 1: WAVEFORMS & R-PEAKS -----
with tab_wave:
    st.subheader("Signal Inspection: Contamination vs. Cleaned ECG")
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    
    # Subplot 1: Noisy vs Raw
    axes[0].plot(time_axis, noisy_signal, color="tab:red", alpha=0.65, label="Noisy Input Signal")
    axes[0].plot(time_axis, raw_clean, color="black", linestyle="--", linewidth=1.2, alpha=0.5, label="Clean Reference")
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].set_title(f"Input Contaminated Signal (Initial SNR: {snr_metrics['snr_initial_db']:.2f} dB)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)
    
    # Subplot 2: Filtered Denoised ECG + R-Peak detection
    axes[1].plot(time_axis, filtered_signal, color="#1f77b4", linewidth=1.5, label="Filtered Zero-Phase ECG")
    if len(r_peaks) > 0:
        peak_times = r_peaks / fs
        peak_vals = filtered_signal[r_peaks]
        axes[1].scatter(peak_times, peak_vals, color="crimson", s=60, zorder=5, label=f"Detected R-Peaks ({len(r_peaks)})")
    axes[1].set_ylabel("Amplitude (mV)")
    axes[1].set_title(f"Cleaned Signal with QRS R-Peak Apex Markers (Final SNR: {snr_metrics['snr_filtered_db']:.2f} dB)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)
    
    # Subplot 3: Pan-Tompkins Energy Signal
    qrs_energy = feat_meta["integrated"]
    axes[2].plot(time_axis, qrs_energy, color="#2ca02c", linewidth=1.2, label="Pan-Tompkins Integrated Energy")
    axes[2].set_ylabel("Energy (a.u.)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_title("QRS Derivative & Moving-Window Energy Integration")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ----- TAB 2: FILTER & SPECTRUM ANALYSIS -----
with tab_filter:
    st.subheader("Digital Filter Design & Spectral Rescue Analysis (Lab 3)")
    
    col_spec1, col_spec2 = st.columns(2)
    
    with col_spec1:
        st.markdown("#### Power Spectral Density (Welch's Method)")
        st.caption("Inspect how powerline hum (50/60 Hz) and baseline wander (<0.5 Hz) are eradicated.")
        
        from scipy.signal import welch
        f_raw, p_raw = welch(noisy_signal, fs=fs, nperseg=min(len(noisy_signal), 512))
        f_filt, p_filt = welch(filtered_signal, fs=fs, nperseg=min(len(filtered_signal), 512))
        
        fig_psd, ax_psd = plt.subplots(figsize=(7, 4.5))
        ax_psd.semilogy(f_raw, p_raw, color="tab:red", alpha=0.7, label="Noisy Spectrum")
        ax_psd.semilogy(f_filt, p_filt, color="tab:blue", linewidth=1.8, label="Filtered Spectrum")
        ax_psd.axvline(lowcut, color="gray", linestyle=":", label=f"Lowcut ({lowcut} Hz)")
        ax_psd.axvline(highcut, color="gray", linestyle="--", label=f"Highcut ({highcut} Hz)")
        if use_notch:
            ax_psd.axvline(notch_freq, color="purple", linestyle="-.", label=f"Notch ({notch_freq} Hz)")
        ax_psd.set_xlabel("Frequency (Hz)")
        ax_psd.set_ylabel("PSD (mV²/Hz)")
        ax_psd.set_title("Welch Spectrum: Pre vs. Post Filtering")
        ax_psd.legend(loc="upper right", fontsize=8)
        ax_psd.grid(True, alpha=0.3)
        st.pyplot(fig_psd)
        plt.close()
        
    with col_spec2:
        st.markdown("#### Filter Frequency Response |H(f)| & Phase")
        st.caption(f"Butterworth Bandpass (Order {bp_order}, {lowcut} Hz - {highcut} Hz)")
        
        if "bandpass" in filter_meta:
            bp_data = filter_meta["bandpass"]
            fig_h, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
            
            ax_mag.plot(bp_data["freqs"], bp_data["mag_db"], color="tab:purple", linewidth=1.8)
            ax_mag.axhline(-3, color="red", linestyle=":", label="-3 dB Cutoff")
            ax_mag.set_ylabel("Magnitude (dB)")
            ax_mag.set_ylim(-60, 5)
            ax_mag.set_title("Filter Transfer Function Magnitude |H(f)|")
            ax_mag.grid(True, alpha=0.3)
            ax_mag.legend(loc="lower right")
            
            ax_phase.plot(bp_data["freqs"], bp_data["phase_deg"], color="tab:orange", linewidth=1.5)
            ax_phase.set_ylabel("Phase (deg)")
            ax_phase.set_xlabel("Frequency (Hz)")
            ax_phase.set_title("Phase Response (Zero-Phase achieved via sosfiltfilt)")
            ax_phase.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig_h)
            plt.close()


# ----- TAB 3: HRV & TIME-FREQUENCY FEATURES -----
with tab_hrv:
    st.subheader("Heart Rate Variability (HRV) & Feature Extraction (Lab 4)")
    
    col_hrv1, col_hrv2 = st.columns([3, 2])
    
    with col_hrv1:
        st.markdown("#### RR-Interval Tachogram")
        if len(hrv["rr_intervals_ms"]) > 1:
            fig_tacho, ax_tacho = plt.subplots(figsize=(8, 4))
            beat_nums = np.arange(1, len(hrv["rr_intervals_ms"]) + 1)
            ax_tacho.plot(beat_nums, hrv["rr_intervals_ms"], marker="o", color="#1f77b4", linewidth=1.5)
            ax_tacho.axhline(np.mean(hrv["rr_intervals_ms"]), color="red", linestyle="--", label=f"Mean RR ({np.mean(hrv['rr_intervals_ms']):.1f} ms)")
            ax_tacho.set_xlabel("Beat Number")
            ax_tacho.set_ylabel("RR Interval (ms)")
            ax_tacho.set_title("Beat-to-Beat RR Interval Sequence")
            ax_tacho.legend()
            ax_tacho.grid(True, alpha=0.3)
            st.pyplot(fig_tacho)
            plt.close()
        else:
            st.warning("Need at least 2 detected beats to render the RR Tachogram.")
            
    with col_hrv2:
        st.markdown("#### Extracted Clinical Features Table")
        feat_display = pd.DataFrame([
            {"Feature": "Heart Rate", "Value": f"{features['Heart_Rate_BPM']} BPM", "Domain": "Time (HRV)"},
            {"Feature": "SDNN", "Value": f"{features['SDNN_ms']} ms", "Domain": "Time (HRV)"},
            {"Feature": "RMSSD", "Value": f"{features['RMSSD_ms']} ms", "Domain": "Time (HRV)"},
            {"Feature": "pNN50", "Value": f"{features['pNN50_pct']} %", "Domain": "Time (HRV)"},
            {"Feature": "RMS Energy", "Value": f"{features['RMS_Energy']:.4f}", "Domain": "Time (Lab 4)"},
            {"Feature": "Zero-Crossing Rate", "Value": f"{features['ZCR']:.4f}", "Domain": "Time (Lab 4)"},
            {"Feature": "Dominant Frequency", "Value": f"{features['Dominant_Freq_Hz']} Hz", "Domain": "Frequency (Lab 4)"},
            {"Feature": "Spectral Centroid", "Value": f"{features['Spectral_Centroid_Hz']} Hz", "Domain": "Frequency (Lab 4)"},
        ])
        st.dataframe(feat_display, use_container_width=True, hide_index=True)


# ----- TAB 4: MACHINE LEARNING CLASSIFIER -----
with tab_ml:
    st.subheader("Machine Learning: Decision Tree Classifier (Lab 4 Section 5)")
    st.markdown(
        "Following **Lab 4 Section 5**, we train a `DecisionTreeClassifier` on time-domain "
        "(BPM, RMSSD, SDNN, ZCR, RMS) and frequency-domain (Dominant Freq, Spectral Centroid) features."
    )
    
    @st.cache_resource
    def get_trained_classifier():
        df_cohort = build_training_cohort(samples_per_class=35, fs=DEFAULT_FS, seed=42)
        clf = ECGDecisionTreeClassifier(max_depth=4, random_state=42)
        res = clf.train(df_cohort)
        return clf, df_cohort, res
        
    clf, df_cohort, train_results = get_trained_classifier()
    
    col_ml1, col_ml2 = st.columns(2)
    
    with col_ml1:
        st.markdown(f"#### Model Performance on Test Set (Accuracy: **{train_results['test_acc']*100:.1f}%**)")
        
        # Confusion matrix
        from sklearn.metrics import ConfusionMatrixDisplay
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4.5))
        ConfusionMatrixDisplay.from_predictions(
            train_results["test_data"][1],
            train_results["test_data"][2],
            display_labels=["Normal", "Brady", "Tachy", "Arrhythmia"],
            cmap="Blues",
            ax=ax_cm,
            colorbar=False,
        )
        ax_cm.set_title(f"Test Confusion Matrix (Accuracy: {train_results['test_acc']*100:.1f}%)")
        ax_cm.grid(False)
        st.pyplot(fig_cm)
        plt.close()
        
    with col_ml2:
        st.markdown("#### Feature Importance Analysis")
        st.caption("Shows which DSP features the Decision Tree relies upon to classify arrhythmias.")
        
        fig_imp, ax_imp = plt.subplots(figsize=(6, 4.5))
        importances = train_results["feature_importances"]
        importances.sort_values().plot(kind="barh", color="#1f77b4", ax=ax_imp)
        ax_imp.set_xlabel("Normalized Gini Importance")
        ax_imp.set_title("Decision Tree Feature Importances")
        ax_imp.grid(True, alpha=0.3)
        st.pyplot(fig_imp)
        plt.close()
        
    st.divider()
    
    # Live single prediction on the active signal
    st.markdown("#### Real-time ML Prediction on Active Signal")
    pred_res = clf.predict_single(features)
    
    col_p1, col_p2 = st.columns([1, 2])
    with col_p1:
        st.metric("ML Predicted Class", pred_res["predicted_class_name"], delta=f"Confidence: {pred_res['confidence']*100:.1f}%")
    with col_p2:
        st.markdown("**Class Probability Distribution:**")
        prob_df = pd.DataFrame(list(pred_res["probabilities"].items()), columns=["Cardiac Condition", "Probability"])
        st.bar_chart(prob_df.set_index("Cardiac Condition"))


# ----- TAB 5: LAB FOUNDATIONS GUIDE -----
with tab_docs:
    st.subheader("📚 Mapping to Course Labs")
    
    st.markdown(
        r"""
        This project integrates the theoretical and practical foundations taught across the 4 DSP course labs:
        
        | Lab Module | Lab Topics Covered | Project Implementation |
        | :--- | :--- | :--- |
        | **[Lab 1: Signal Fundamentals](file:///home/amin/My%20folders/University files/DSP/Section/Lab_1_DSP.ipynb)** | Continuous vs. Discrete signals, mathematical definition $x[n] = x(n T_s)$, amplitude and sampling interval. | High-fidelity representation of continuous cardiac potentials converted into discrete 360 Hz arrays. |
        | **[Lab 2: Sampling & Noise](file:///home/amin/My%20folders/University files/DSP/Section/Lab2_DSP_Sampling_and_Noise.ipynb)** | Nyquist theorem, aliasing, noise types (Gaussian, low-frequency drift, harmonics), SNR calculation, MSE/RMSE metrics. | Modular noise generator simulating baseline drift (<0.5 Hz), 50/60 Hz powerline hum, and AWGN; rigorous $\Delta\text{SNR}$ metrics. |
        | **[Lab 3: Digital Filters](file:///home/amin/My%20folders/University files/DSP/Section/Lab%203_Digital_Filters.ipynb)** | Butterworth filter design (`butter`), Second-Order Sections (`sos`), zero-phase filtering (`sosfiltfilt`), Notch filters, Welch PSD. | Clinical zero-phase IIR bandpass (0.5–45 Hz) preventing phase distortion of R-peaks; IIR notch (50/60 Hz) powerline suppression. |
        | **[Lab 4: Time-Frequency Features](file:///home/amin/My%20folders/University files/DSP/Section/DSP_Lab%204_Time_Frequency_Features.ipynb)** | Time-domain features (RMS, ZCR), Frequency features (FFT, Dominant Freq, Centroid), Decision Tree classification. | Algorithmic Pan-Tompkins QRS detector, RR intervals, Heart Rate Variability (RMSSD, SDNN), spectral centroid, and Decision Tree classifier. |
        """
    )
    
    st.info(
        "💡 **Presentation Tip**: For your live presentation, demonstrate the **Noise Contamination** sliders in the sidebar, "
        "show the dramatic **SNR gain (+18 dB)** in Tab 1, and show how the **Decision Tree Feature Importance** in Tab 4 aligns with clinical intuition (BPM separates tachycardia/bradycardia, while RMSSD isolates arrhythmia)."
    )
