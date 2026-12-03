"""
Data Loader & Synthetic ECG Generator Module.
Provides both real clinical ECG records (MIT-BIH via SciPy) and realistic synthetic
ECG signals modeling various cardiac conditions (Normal, Tachycardia, Bradycardia, Arrhythmia).
"""

import os
import numpy as np
from pathlib import Path

DEFAULT_FS = 360  # Standard MIT-BIH sampling rate (Hz)


def load_real_ecg(data_dir=None):
    """
    Load real clinical 1-lead ECG from MIT-BIH record 208 (sampled at 360 Hz).
    Reads from local preprocessed cache (ecg.npy) or falls back to scipy.datasets.
    
    Returns:
        ecg (np.ndarray): 1D ECG array in mV.
        fs (int): Sampling frequency in Hz (360).
    """
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data"
    else:
        data_dir = Path(data_dir)
        
    npy_file = data_dir / "ecg.npy"
    if npy_file.exists():
        return np.load(npy_file), DEFAULT_FS
        
    local_dat = data_dir / "ecg.dat"
    if local_dat.exists():
        try:
            with np.load(local_dat) as f:
                ecg = f["ecg"].astype(int)
                return (ecg - 1024) / 200.0, DEFAULT_FS
        except Exception:
            pass

    # Fallback to scipy.datasets
    try:
        from scipy.datasets import electrocardiogram
        return electrocardiogram(), DEFAULT_FS
    except Exception as e:
        raise RuntimeError(f"Could not load real ECG data: {e}")


def get_ecg_preset_segment(preset_name="Normal Sinus Rhythm (Real)", duration_sec=10.0, fs=DEFAULT_FS):
    """
    Retrieve specific annotated segments from the MIT-BIH dataset or generate synthetic equivalents.
    
    Presets available:
        - 'Normal Sinus Rhythm (Real)': Stable normal sinus beats (t = 10s to 10s+duration).
        - 'Ventricular Arrhythmia (Real)': MIT-BIH segment containing irregular PVC ectopic beats (t = 210s).
        - 'Sinus Bradycardia (Synthetic)': Slow heart rate (~45 BPM).
        - 'Sinus Tachycardia (Synthetic)': Fast heart rate (~125 BPM).
        - 'Cardiac Arrhythmia / PVCs (Synthetic)': Variable RR intervals with premature abnormal beats.
    """
    duration_samples = int(duration_sec * fs)
    
    if "Real" in preset_name:
        ecg_full, _ = load_real_ecg()
        if "Normal" in preset_name:
            start_sample = int(12.0 * fs)
        else:  # Ventricular Arrhythmia
            start_sample = int(210.0 * fs)
            
        segment = ecg_full[start_sample : start_sample + duration_samples].copy()
        time_axis = np.arange(len(segment)) / fs
        return segment, time_axis, fs
    
    # Synthetic options
    if "Bradycardia" in preset_name:
        return generate_synthetic_ecg(duration_sec=duration_sec, fs=fs, heart_rate=45, condition="normal")
    elif "Tachycardia" in preset_name:
        return generate_synthetic_ecg(duration_sec=duration_sec, fs=fs, heart_rate=125, condition="normal")
    elif "Arrhythmia" in preset_name:
        return generate_synthetic_ecg(duration_sec=duration_sec, fs=fs, heart_rate=75, condition="arrhythmia")
    else:
        return generate_synthetic_ecg(duration_sec=duration_sec, fs=fs, heart_rate=72, condition="normal")


def _single_ecg_cycle(dt=1/360, is_pvc=False):
    """
    Generate an idealized P-Q-R-S-T cardiac waveform using Gaussian wave components.
    
    Mathematical formula for each wave component i in {P, Q, R, S, T}:
        w_i(t) = a_i * exp( - (t - mu_i)^2 / (2 * sigma_i^2) )
    """
    if not is_pvc:
        # Standard normal morphology (amplitudes in mV, times in seconds relative to cycle start)
        waves = [
            {"name": "P", "amp": 0.15, "width": 0.035, "center": 0.12},
            {"name": "Q", "amp": -0.12, "width": 0.015, "center": 0.18},
            {"name": "R", "amp": 1.30, "width": 0.025, "center": 0.22},
            {"name": "S", "amp": -0.25, "width": 0.020, "center": 0.26},
            {"name": "T", "amp": 0.30, "width": 0.070, "center": 0.42},
        ]
        cycle_len_sec = 0.65
    else:
        # Premature Ventricular Contraction (wide, inverted, high amplitude, absent P-wave)
        waves = [
            {"name": "Q_pvc", "amp": 0.20, "width": 0.04, "center": 0.10},
            {"name": "R_pvc", "amp": -1.60, "width": 0.08, "center": 0.20},  # Deep broad inverted QRS
            {"name": "T_pvc", "amp": 0.60, "width": 0.10, "center": 0.38},   # Tall discordant T wave
        ]
        cycle_len_sec = 0.55
        
    t = np.arange(0, cycle_len_sec, dt)
    signal = np.zeros_like(t)
    for w in waves:
        signal += w["amp"] * np.exp(-((t - w["center"]) ** 2) / (2 * (w["width"] ** 2)))
        
    return signal, cycle_len_sec


def generate_synthetic_ecg(duration_sec=10.0, fs=DEFAULT_FS, heart_rate=72, condition="normal", seed=42):
    """
    Generate a realistic continuous synthetic ECG signal over a specified duration.
    
    Parameters:
        duration_sec (float): Signal length in seconds.
        fs (int): Sampling frequency in Hz.
        heart_rate (float): Target heart rate in beats per minute (BPM).
        condition (str): 'normal', 'arrhythmia', 'bradycardia', or 'tachycardia'.
        seed (int): Random seed for reproducibility.
        
    Returns:
        signal (np.ndarray): Generated 1D ECG voltage signal.
        t (np.ndarray): Time axis in seconds.
        fs (int): Sampling rate.
    """
    rng = np.random.default_rng(seed)
    total_samples = int(duration_sec * fs)
    output = np.zeros(total_samples)
    
    target_rr = 60.0 / heart_rate  # Mean RR interval in seconds
    current_time = 0.0
    
    while current_time < duration_sec:
        # Determine if next beat is a PVC (in arrhythmia mode)
        is_pvc = False
        if condition == "arrhythmia" and current_time > 1.5:
            # 25% chance of an ectopic premature beat
            if rng.random() < 0.28:
                is_pvc = True
                
        cycle, cycle_dur = _single_ecg_cycle(dt=1/fs, is_pvc=is_pvc)
        start_idx = int(current_time * fs)
        end_idx = min(start_idx + len(cycle), total_samples)
        
        if start_idx < total_samples:
            output[start_idx:end_idx] += cycle[:end_idx - start_idx]
            
        # Calculate next RR interval
        if is_pvc:
            # Premature beat comes early, followed by compensatory pause
            current_time += target_rr * 0.65
        elif condition == "arrhythmia":
            # High jitter in RR interval
            rr_jitter = rng.normal(0, 0.18 * target_rr)
            current_time += max(0.35, target_rr + rr_jitter)
        else:
            # Natural subtle respiratory sinus arrhythmia (RSA, ~2% jitter)
            rsa_mod = 0.03 * np.sin(2 * np.pi * 0.25 * current_time)
            current_time += target_rr * (1.0 + rsa_mod)
            
    # Add subtle baseline physiological offset (mean ~ -0.1 mV)
    output += -0.05
    time_axis = np.arange(total_samples) / fs
    return output, time_axis, fs
