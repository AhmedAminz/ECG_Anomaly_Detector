"""
Feature Extraction Module (Lab 4 Principles).
Extracts Time-Domain (R-peaks, RR-intervals, HRV, RMS, ZCR) and
Frequency-Domain (Dominant Frequency, Spectral Centroid, Welch PSD) features.
"""

import numpy as np
from scipy import signal


def detect_r_peaks(ecg_signal, fs=360.0, min_dist_sec=0.25):
    """
    Pan-Tompkins inspired algorithmic R-peak detector.
    
    Steps:
        1. Bandpass filter (5-15 Hz) to isolate QRS energy.
        2. Five-point derivative: y[n] = (1/8T) * (-x[n-2] - 2x[n-1] + 2x[n+1] + x[n+2])
        3. Non-linear squaring: amplifies steep slopes, makes all values positive.
        4. Moving-window integrator (150 ms window).
        5. Adaptive threshold peak detection with physical refractory period (min_dist_sec).
        6. Local maximum alignment on original filtered ECG to pinpoint true R-peak apex.
        
    Returns:
        peak_indices (np.ndarray): Sample indices of detected R-peaks.
        qrs_integrated (np.ndarray): Integrated energy signal (useful for visualization).
    """
    # 1. Bandpass 5-15 Hz
    nyq = 0.5 * fs
    b_qrs, a_qrs = signal.butter(2, [max(1.0, 5.0) / nyq, min(0.99, 18.0 / nyq)], btype="bandpass")
    filt = signal.filtfilt(b_qrs, a_qrs, ecg_signal)
    
    # 2. Derivative approximation
    diff = np.diff(filt, prepend=filt[0])
    
    # 3. Squaring
    squared = diff ** 2
    
    # 4. Moving window integration (~150 ms window)
    window_len = int(0.15 * fs)
    kernel = np.ones(window_len) / window_len
    integrated = np.convolve(squared, kernel, mode="same")
    
    # 5. Adaptive peak finding on integrated signal
    min_dist_samples = int(min_dist_sec * fs)
    threshold = 0.35 * np.max(integrated) if len(integrated) > 0 else 0.0
    cand_peaks, _ = signal.find_peaks(integrated, height=threshold, distance=min_dist_samples)
    
    # 6. Refine peaks to find actual R-peak maximum on raw/filtered signal within +/- 75 ms window
    search_win = int(0.075 * fs)
    r_peaks = []
    for cp in cand_peaks:
        left = max(0, cp - search_win)
        right = min(len(ecg_signal), cp + search_win)
        local_apex = left + np.argmax(ecg_signal[left:right])
        r_peaks.append(local_apex)
        
    r_peaks = np.array(sorted(list(set(r_peaks))), dtype=int)
    return r_peaks, integrated


def compute_hrv_features(r_peaks, fs=360.0):
    """
    Computes clinical Heart Rate and Heart Rate Variability (HRV) metrics from R-peaks.
    
    Metrics:
        - Heart Rate (BPM): 60 / mean(RR)
        - SDNN (ms): Standard deviation of normal-to-normal intervals (overall variability)
        - RMSSD (ms): Root Mean Square of Successive Differences (beat-to-beat variability)
        - pNN50 (%): Percentage of adjacent intervals that differ by more than 50 ms
        - Min / Max Heart Rate (BPM)
    """
    if len(r_peaks) < 2:
        return {
            "num_beats": len(r_peaks),
            "bpm": 0.0,
            "sdnn_ms": 0.0,
            "rmssd_ms": 0.0,
            "pnn50_pct": 0.0,
            "rr_intervals_sec": np.array([]),
            "rr_intervals_ms": np.array([]),
            "instant_bpm": np.array([]),
        }
        
    rr_samples = np.diff(r_peaks)
    rr_sec = rr_samples / fs
    rr_ms = rr_sec * 1000.0
    
    mean_rr_sec = float(np.mean(rr_sec))
    bpm = 60.0 / mean_rr_sec if mean_rr_sec > 0 else 0.0
    
    sdnn = float(np.std(rr_ms, ddof=1)) if len(rr_ms) > 1 else 0.0
    
    diff_rr = np.diff(rr_ms)
    rmssd = float(np.sqrt(np.mean(diff_rr ** 2))) if len(diff_rr) > 0 else 0.0
    
    nn50 = np.sum(np.abs(diff_rr) > 50.0) if len(diff_rr) > 0 else 0
    pnn50 = float(100.0 * nn50 / len(diff_rr)) if len(diff_rr) > 0 else 0.0
    
    instant_bpm = 60.0 / np.maximum(rr_sec, 0.01)
    
    return {
        "num_beats": int(len(r_peaks)),
        "bpm": round(bpm, 1),
        "sdnn_ms": round(sdnn, 2),
        "rmssd_ms": round(rmssd, 2),
        "pnn50_pct": round(pnn50, 1),
        "min_bpm": round(float(np.min(instant_bpm)), 1),
        "max_bpm": round(float(np.max(instant_bpm)), 1),
        "rr_intervals_sec": rr_sec,
        "rr_intervals_ms": rr_ms,
        "instant_bpm": instant_bpm,
    }


def compute_time_domain_features(signal_data):
    """
    Time-domain features as taught in Lab 4 Section 2.2:
        - RMS Energy: sqrt( (1/N) * sum(x[n]^2) )
        - Zero-Crossing Rate (ZCR): rate of sign changes
        - Peak-to-Peak Amplitude: max(x) - min(x)
    """
    rms = float(np.sqrt(np.mean(signal_data ** 2)))
    
    # ZCR formula from Lab 4
    signs = np.sign(signal_data)
    signs[signs == 0] = 1
    zcr = float(np.mean(np.abs(np.diff(signs)) > 0))
    
    ptp = float(np.ptp(signal_data))
    
    return {
        "RMS": round(rms, 4),
        "ZCR": round(zcr, 4),
        "PeakToPeak": round(ptp, 4),
    }


def compute_spectral_features(signal_data, fs=360.0, nperseg=256):
    """
    Frequency-domain features using Welch's PSD as in Lab 3 and Lab 4:
        - Dominant Frequency: frequency bin carrying the peak power
        - Spectral Centroid: center of mass of the spectrum
        - Total Spectral Power
    """
    nperseg = min(len(signal_data), nperseg)
    freqs, psd = signal.welch(signal_data, fs=fs, nperseg=nperseg)
    
    # Dominant frequency
    dom_idx = np.argmax(psd)
    dom_freq = float(freqs[dom_idx])
    
    # Spectral Centroid: sum(f * P(f)) / sum(P(f))
    psd_sum = np.sum(psd)
    if psd_sum > 1e-12:
        centroid = float(np.sum(freqs * psd) / psd_sum)
    else:
        centroid = 0.0
        
    return {
        "freqs": freqs,
        "psd": psd,
        "Dominant_Freq_Hz": round(dom_freq, 2),
        "Spectral_Centroid_Hz": round(centroid, 2),
        "Total_Power": round(float(psd_sum), 4),
    }


def extract_full_feature_vector(ecg_signal, fs=360.0):
    """
    Extracts a comprehensive unified feature dictionary combining
    time-domain, frequency-domain, and HRV cardiac parameters.
    """
    r_peaks, integrated = detect_r_peaks(ecg_signal, fs=fs)
    hrv = compute_hrv_features(r_peaks, fs=fs)
    time_feat = compute_time_domain_features(ecg_signal)
    spec_feat = compute_spectral_features(ecg_signal, fs=fs)
    
    features = {
        "Heart_Rate_BPM": hrv["bpm"],
        "SDNN_ms": hrv["sdnn_ms"],
        "RMSSD_ms": hrv["rmssd_ms"],
        "pNN50_pct": hrv["pnn50_pct"],
        "RMS_Energy": time_feat["RMS"],
        "ZCR": time_feat["ZCR"],
        "PeakToPeak_mV": time_feat["PeakToPeak"],
        "Dominant_Freq_Hz": spec_feat["Dominant_Freq_Hz"],
        "Spectral_Centroid_Hz": spec_feat["Spectral_Centroid_Hz"],
    }
    
    metadata = {
        "r_peaks": r_peaks,
        "integrated": integrated,
        "hrv": hrv,
        "spectral": spec_feat,
    }
    
    return features, metadata
