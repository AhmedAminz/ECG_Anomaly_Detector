# 🫀 CardioDSP: Biomedical ECG Denoising & Arrhythmia Screener

A comprehensive, lightweight biomedical Digital Signal Processing (DSP) and Machine Learning project designed for university presentations. Built upon the foundational techniques covered in **Labs 1 through 4** of the DSP university course curriculum.

---

## 🌟 Key Features

- **Real Clinical & Synthetic ECG Data:** Ingests the gold-standard MIT-BIH Arrhythmia Database record 208 (sampled at 360 Hz) and provides an analytical Gaussian-sum P-Q-R-S-T wave generator for controlled physiological conditions.
- **Realistic Noise Contamination (Lab 2):** Injects baseline wander ($<0.5\text{ Hz}$), 50/60 Hz powerline hum with harmonics, and AWGN muscle tremor, calculating Signal-to-Noise Ratio (SNR) and RMSE.
- **Zero-Phase Digital Filtering (Lab 3):** Butterworth bandpass (0.5–45 Hz) via Second-Order Sections (`sos`) and bidirectional `sosfiltfilt` ensuring zero phase distortion, combined with an IIR notch filter, yielding **$\Delta\text{SNR} > +18\text{ dB}$**.
- **QRS & HRV Feature Extraction (Lab 4):** Pan-Tompkins inspired algorithmic R-peak detection, beat-to-beat RR-interval tachograms, and clinical Heart Rate Variability metrics (BPM, RMSSD, SDNN, pNN50, ZCR, and Welch PSD).
- **Dual-Engine Triage & ML Classification (Lab 4):** Deterministic clinical threshold rules combined with a trained `DecisionTreeClassifier` (scikit-learn) with confusion matrix and feature importance visualization.
- **Acoustic Heartbeat Sonification:** Synthesizes an audible rhythmic audio track in the browser corresponding to detected heart contractions.
- **Interactive Streamlit Dashboard:** Web-based presentation interface featuring interactive parameter controls, multi-tab signal analysis, and real-time classification.
- **Publication-Quality Project Planning PDF:** Formally structured, 3-page project planning document complete with Work Breakdown Structure (WBS), KPIs, and Risk Mitigation Matrix.

---

## 📂 Project Structure

```text
/home/amin/My folders/University files/DSP/ECG_Anomaly_Detector/
├── CardioDSP_End_to_End_Master_Walkthrough.ipynb  # 📓 All-in-one Master Narrative Notebook
├── app.py                      # Interactive Streamlit dashboard
├── run_app.sh                  # One-click execution shell script
├── requirements.txt            # Python dependencies
├── README.md                   # Full project documentation & guide
├── data/
│   ├── ecg.npy                 # Cached preprocessed MIT-BIH ECG record (108,000 samples @ 360 Hz)
│   └── ecg.dat                 # SciPy raw binary archive
├── docs/
│   ├── PROJECT_PLANNING.pdf    # Presentation-ready Project Proposal & Planning PDF
│   ├── DSP_THEORY_GUIDE.md     # Detailed mathematical foundations & derivations
│   └── generate_pdf.py         # Python script used to author the planning PDF
├── notebooks/
│   ├── 01_ECG_Signal_Rescue_and_Denoising.ipynb           # 📓 Part 1: Noise & Zero-Phase Filtering
│   ├── 02_QRS_Detection_and_Arrhythmia_Classification.ipynb # 📓 Part 2: Pan-Tompkins & ML Classification
│   ├── CardioDSP_End_to_End_Master_Walkthrough.ipynb      # 📓 Master End-to-End Walkthrough
│   └── build_notebooks.py      # Notebook generator and executor script
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data ingestion & synthetic Gaussian ECG generation
│   ├── noise_generator.py      # Multi-source contamination & SNR/RMSE calculation
│   ├── filters.py              # Butterworth SOS bandpass, notch, and zero-phase filtering
│   ├── feature_extractor.py    # Pan-Tompkins QRS detection, HRV (RMSSD/SDNN), RMS, ZCR
│   └── classifier.py           # Clinical triage rules & Decision Tree classifier
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Automated unit test suite verifying all modules
```

---

## 🔗 Direct Mapping to Course Labs

| Course Lab | Theoretical Concept | Project Implementation |
| :--- | :--- | :--- |
| **[Lab 1: Signal Fundamentals](file:///home/amin/My%20folders/University%20files/DSP/Section/Lab_1_DSP.ipynb)** | Continuous vs. Discrete signals, sampling period $T_s$, amplitude scaling. | Calibrated millivolt ECG arrays ($f_s = 360\text{ Hz}$, $T_s = 2.78\text{ ms}$). |
| **[Lab 2: Sampling & Noise](file:///home/amin/My%20folders/University%20files/DSP/Section/Lab2_DSP_Sampling_and_Noise.ipynb)** | Nyquist theorem, aliasing, noise types, SNR in dB, MSE and RMSE. | Contamination simulator (drift, 50 Hz hum, AWGN), rigorous $\Delta\text{SNR}$ evaluation. |
| **[Lab 3: Digital Filters](file:///home/amin/My%20folders/University%20files/DSP/Section/Lab%203_Digital_Filters.ipynb)** | Butterworth filters, SOS stability, `sosfiltfilt` zero-phase filtering, notch filters. | Zero-phase IIR bandpass (0.5–45 Hz) eliminating phase delay, IIR notch, and Welch PSD. |
| **[Lab 4: Time-Frequency ML](file:///home/amin/My%20folders/University%20files/DSP/Section/DSP_Lab%204_Time_Frequency_Features.ipynb)** | RMS, ZCR, dominant frequency, spectral centroid, Decision Tree classification. | Pan-Tompkins QRS detector, RR tachogram, RMSSD, Decision Tree classifier & confusion matrix. |

---

## 🚀 Quick Start Guide

### 1. Launch the Interactive Dashboard
Run the provided launcher script (uses the preconfigured `ml_dl` environment):

```bash
cd "/home/amin/My folders/University files/DSP/ECG_Anomaly_Detector"
./run_app.sh
```

Or run via streamlit directly:
```bash
/home/amin/miniconda3/envs/ml_dl/bin/streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

### 2. Run the Unit Test Suite
Verify that all mathematical transformations and pipelines pass:

```bash
/home/amin/miniconda3/envs/ml_dl/bin/python tests/test_pipeline.py
```

### 3. Rebuild the Project Planning PDF
If you update the proposal specifications, rebuild the PDF with:

```bash
/home/amin/miniconda3/envs/ml_dl/bin/python docs/generate_pdf.py
```
The output document will be saved to [`docs/PROJECT_PLANNING.pdf`](file:///home/amin/My%20folders/University%20files/DSP/ECG_Anomaly_Detector/docs/PROJECT_PLANNING.pdf).

---

## 🎤 Presentation & Live Demonstration Protocol

When presenting to professors or evaluators, follow this recommended walkthrough:

1. **Demonstrate the Problem (Pre-Filter):**
   - In the sidebar, select **Normal Sinus Rhythm (Real MIT-BIH)**.
   - Enable **Noise Contamination** with baseline drift ($0.35$), powerline hum ($0.15$), and EMG noise ($0.08$).
   - Point out how baseline wander and 50 Hz hum obscure the diagnostic features in the raw waveform.

2. **Demonstrate the DSP Signal Rescue:**
   - In Tab 1, show the **+18 dB SNR Improvement** and how the zero-phase blue filtered trace recovers the clean reference without any phase or time delay.
   - Explain why `sosfiltfilt` is mandatory: standard causal filters shift R-peaks, corrupting interval timing.

3. **Verify in the Frequency Domain (Tab 2):**
   - Open Tab 2 to display the **Welch Power Spectral Density**.
   - Show the sharp cancellation notch at 50 Hz and the attenuation of frequencies below 0.5 Hz and above 45 Hz.

4. **Play the Audio Sonification:**
   - Click play on the **Heartbeat Sonification** player above the tabs.
   - The audience will audibly hear steady beeps aligned with the detected QRS complexes.

5. **Trigger Arrhythmia & Machine Learning (Tabs 3 & 4):**
   - Switch the sidebar to **Cardiac Arrhythmia / PVCs (Synthetic)** or **Ventricular Arrhythmia (Real)**.
   - Observe the diagnostic triage status instantly switch from green to red (**Cardiac Arrhythmia**).
   - In Tab 3, point out the erratic RR-interval tachogram and elevated RMSSD ($>200\text{ ms}$).
   - In Tab 4, show the Decision Tree classification and explain why **BPM** and **RMSSD** hold the highest Gini feature importance.
