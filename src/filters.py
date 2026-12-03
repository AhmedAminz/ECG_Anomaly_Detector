"""
Digital Filtering Module (Lab 3 Principles).
Implements Butterworth Bandpass, Notch (IIR), and Zero-Phase (sosfiltfilt) Filtering.
"""

import numpy as np
from scipy import signal


def design_bandpass_butterworth(lowcut=0.5, highcut=45.0, fs=360.0, order=3):
    """
    Design a Butterworth bandpass filter using Second-Order Sections (SOS).
    
    SOS format is numerically stable, avoiding coefficient quantization errors
    often present in standard [b, a] transfer function representations.
    
    Parameters:
        lowcut (float): Lower -3dB cutoff frequency in Hz (removes baseline wander).
        highcut (float): Upper -3dB cutoff frequency in Hz (removes high-frequency EMG noise).
        fs (float): Sampling frequency in Hz.
        order (int): Filter order per section.
        
    Returns:
        sos (np.ndarray): Second-order sections representation.
    """
    nyquist = 0.5 * fs
    low = max(0.01, lowcut) / nyquist
    high = min(0.99, highcut / nyquist)
    
    if low >= high:
        raise ValueError(f"lowcut ({lowcut} Hz) must be strictly less than highcut ({highcut} Hz).")
        
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return sos


def apply_zero_phase_bandpass(data, lowcut=0.5, highcut=45.0, fs=360.0, order=3):
    """
    Apply zero-phase bandpass filtering via sosfiltfilt.
    
    Filtering forward and backward completely cancels phase distortion,
    ensuring R-peaks and morphological landmarks do not shift in time.
    """
    sos = design_bandpass_butterworth(lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    filtered = signal.sosfiltfilt(sos, data)
    return filtered, sos


def design_notch_filter(notch_freq=50.0, quality_factor=30.0, fs=360.0):
    """
    Design an IIR notch filter to remove powerline hum (50 Hz or 60 Hz).
    
    Parameters:
        notch_freq (float): Frequency to eliminate in Hz.
        quality_factor (float): Q factor = f0 / delta_f. Higher Q means a narrower notch.
        fs (float): Sampling rate.
        
    Returns:
        b, a (np.ndarray, np.ndarray): Filter transfer function coefficients.
    """
    b, a = signal.iirnotch(notch_freq, quality_factor, fs=fs)
    return b, a


def apply_notch_filter(data, notch_freq=50.0, quality_factor=30.0, fs=360.0):
    """
    Apply zero-phase notch filter using filtfilt.
    """
    b, a = design_notch_filter(notch_freq=notch_freq, quality_factor=quality_factor, fs=fs)
    filtered = signal.filtfilt(b, a, data)
    return filtered, (b, a)


def compute_filter_frequency_response(sos, fs=360.0, n_points=512):
    """
    Compute the frequency response (magnitude in dB and phase in degrees)
    of a digital filter represented in SOS format.
    
    Returns:
        freqs (np.ndarray): Frequency points in Hz.
        magnitude_db (np.ndarray): |H(f)| in decibels (dB).
        phase_deg (np.ndarray): Phase in degrees.
    """
    w, h = signal.sosfreqz(sos, worN=n_points, fs=fs)
    magnitude_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-6))
    phase_deg = np.unwrap(np.angle(h)) * 180.0 / np.pi
    return w, magnitude_db, phase_deg


def moving_average_filter(data, window_size=5):
    """
    Simple moving average smoothing filter (as presented in Lab 2 Section 11).
    Used as a baseline comparison against IIR Butterworth filters.
    """
    kernel = np.ones(window_size) / window_size
    # Mode='same' keeps output length identical
    return np.convolve(data, kernel, mode="same")


def ecg_clean_pipeline(raw_signal, fs=360.0,
                       use_bandpass=True, lowcut=0.5, highcut=45.0, bp_order=3,
                       use_notch=True, notch_freq=50.0, notch_q=30.0):
    """
    Complete end-to-end clinical DSP filtering pipeline for ECG signals.
    
    Processing Steps:
        1. Notch filter: Eliminates 50/60 Hz powerline hum.
        2. Zero-Phase Butterworth Bandpass: Eliminates baseline wander & high-frequency EMG noise.
    
    Returns:
        clean_signal (np.ndarray): Denoised ECG signal.
        filter_metadata (dict): Metadata including SOS parameters and frequency response.
    """
    processed = raw_signal.copy()
    metadata = {}
    
    if use_notch:
        processed, notch_coeff = apply_notch_filter(
            processed, notch_freq=notch_freq, quality_factor=notch_q, fs=fs
        )
        metadata["notch"] = {"freq": notch_freq, "q": notch_q}
        
    if use_bandpass:
        processed, sos = apply_zero_phase_bandpass(
            processed, lowcut=lowcut, highcut=highcut, fs=fs, order=bp_order
        )
        freqs, mag_db, phase = compute_filter_frequency_response(sos, fs=fs)
        metadata["bandpass"] = {
            "lowcut": lowcut,
            "highcut": highcut,
            "order": bp_order,
            "sos": sos,
            "freqs": freqs,
            "mag_db": mag_db,
            "phase_deg": phase,
        }
        
    return processed, metadata
