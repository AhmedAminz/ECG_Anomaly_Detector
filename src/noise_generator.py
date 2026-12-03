"""
Noise Generator & Signal Metrics Module (Lab 2 Principles).
Implements realistic biomedical noise contamination and rigorous SNR/MSE calculations.
"""

import numpy as np


def add_baseline_wander(signal, fs, amplitude=0.5, freq=0.25):
    """
    Simulates respiratory baseline wander (low-frequency drift < 0.5 Hz).
    
    Formula:
        n_bw[t] = A * sin(2 * pi * f * t) + 0.3 * A * cos(2 * pi * 0.1 * t)
    """
    t = np.arange(len(signal)) / fs
    drift = amplitude * np.sin(2 * np.pi * freq * t) + (0.3 * amplitude) * np.cos(2 * np.pi * 0.1 * t)
    return signal + drift, drift


def add_powerline_hum(signal, fs, amplitude=0.15, freq=50.0):
    """
    Simulates mains powerline electromagnetic interference (50 Hz or 60 Hz + 2nd harmonic).
    
    Formula:
        n_pl[t] = A * sin(2 * pi * f * t) + 0.25 * A * sin(2 * pi * 2f * t)
    """
    t = np.arange(len(signal)) / fs
    hum = amplitude * np.sin(2 * np.pi * freq * t) + 0.25 * amplitude * np.sin(2 * np.pi * (2 * freq) * t)
    return signal + hum, hum


def add_emg_noise(signal, std_dev=0.10, seed=42):
    """
    Simulates electromyographic (EMG) muscle tremor noise using Additive White Gaussian Noise (AWGN).
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, std_dev, size=len(signal))
    return signal + noise, noise


def add_motion_artifact(signal, fs, amplitude=0.8, start_sec=3.0, duration_sec=1.5):
    """
    Simulates abrupt transient electrode movement artifact (sudden DC jump and recovery).
    """
    artifact = np.zeros_like(signal)
    t = np.arange(len(signal)) / fs
    mask = (t >= start_sec) & (t <= start_sec + duration_sec)
    if np.any(mask):
        sub_t = t[mask] - start_sec
        # Bell-shaped transient displacement
        artifact[mask] = amplitude * np.sin(np.pi * sub_t / duration_sec) ** 2
    return signal + artifact, artifact


def contaminate_signal(clean_signal, fs,
                       baseline_amp=0.35, baseline_freq=0.25,
                       powerline_amp=0.15, powerline_freq=50.0,
                       emg_std=0.08,
                       include_motion=False, motion_amp=0.6,
                       seed=42):
    """
    Applies a combined composite noise profile to a clean ECG signal.
    
    Returns:
        noisy_signal (np.ndarray): Contaminated signal.
        total_noise (np.ndarray): Pure noise component (noisy - clean).
    """
    noisy = clean_signal.copy()
    
    if baseline_amp > 0:
        noisy, _ = add_baseline_wander(noisy, fs, amplitude=baseline_amp, freq=baseline_freq)
        
    if powerline_amp > 0:
        noisy, _ = add_powerline_hum(noisy, fs, amplitude=powerline_amp, freq=powerline_freq)
        
    if emg_std > 0:
        noisy, _ = add_emg_noise(noisy, std_dev=emg_std, seed=seed)
        
    if include_motion:
        duration_sec = len(clean_signal) / fs
        start_sec = max(1.0, duration_sec * 0.4)
        noisy, _ = add_motion_artifact(noisy, fs, amplitude=motion_amp, start_sec=start_sec, duration_sec=1.2)
        
    total_noise = noisy - clean_signal
    return noisy, total_noise


# --- Lab 2 Evaluation Metrics ---

def calculate_mse(reference, estimate):
    """Mean Squared Error: (1/N) * sum((reference - estimate)^2)"""
    return float(np.mean((reference - estimate) ** 2))


def calculate_rmse(reference, estimate):
    """Root Mean Squared Error: sqrt(MSE)"""
    return float(np.sqrt(calculate_mse(reference, estimate)))


def calculate_snr(signal_pure, noise_pure):
    """
    Signal-to-Noise Ratio (SNR) in decibels (dB).
    Formula: SNR_dB = 10 * log10( P_signal / P_noise )
    """
    p_signal = np.mean(signal_pure ** 2)
    p_noise = np.mean(noise_pure ** 2)
    
    if p_noise <= 1e-12:
        return 99.9  # Effectively infinite SNR (clean)
    if p_signal <= 1e-12:
        return -99.9
        
    return float(10.0 * np.log10(p_signal / p_noise))


def calculate_snr_improvement(clean_ref, noisy, filtered):
    """
    Calculates delta SNR achieved by the filter:
        Delta_SNR = SNR(clean, clean - filtered) - SNR(clean, clean - noisy)
    Zero-mean centers the signals to avoid penalizing the filter for removing
    uninformative DC offsets (0 Hz).
    """
    clean_zm = clean_ref - np.mean(clean_ref)
    noisy_zm = noisy - np.mean(noisy)
    filtered_zm = filtered - np.mean(filtered)
    
    initial_noise = noisy_zm - clean_zm
    residual_noise = filtered_zm - clean_zm
    
    snr_initial = calculate_snr(clean_zm, initial_noise)
    snr_residual = calculate_snr(clean_zm, residual_noise)
    improvement = snr_residual - snr_initial
    
    return {
        "snr_initial_db": snr_initial,
        "snr_filtered_db": snr_residual,
        "delta_snr_db": improvement,
        "initial_rmse": calculate_rmse(clean_zm, noisy_zm),
        "residual_rmse": calculate_rmse(clean_zm, filtered_zm),
    }
