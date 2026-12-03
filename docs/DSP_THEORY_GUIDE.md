# 🔬 CardioDSP Theory & Mathematical Guide

This document presents the detailed mathematical foundations and Digital Signal Processing (DSP) theory implemented in **CardioDSP**, linking each component directly to the course laboratories.

---

## 1. Signal Representation & Digitization ([Lab 1](file:///home/amin/My%20folders/University%20files/DSP/Section/Lab_1_DSP.ipynb))

In clinical cardiac monitoring, the continuous biopotential on the skin surface is denoted by $x_a(t)$ in millivolts ($\text{mV}$). The discrete representation obtained through sampling at frequency $f_s = 360\text{ Hz}$ is given by:

$$x[n] = x_a(n \cdot T_s), \quad \text{where } T_s = \frac{1}{f_s} \approx 2.78\text{ ms}$$

The fundamental physiological ECG landmarks comprise:
- **P-wave:** Atrial depolarization ($100\text{–}120\text{ ms}$ duration).
- **QRS Complex:** Rapid ventricular depolarization ($80\text{–}120\text{ ms}$ duration, dominant frequency $10\text{–}25\text{ Hz}$).
- **T-wave:** Ventricular repolarization ($160\text{ ms}$ duration).

---

## 2. Noise Modeling & Signal-to-Noise Ratio ([Lab 2](file:///home/amin/My%20folders/University%20files/DSP/Section/Lab2_DSP_Sampling_and_Noise.ipynb))

Real-world clinical recordings $y[n]$ are corrupted by additive composite noise sources:

$$y[n] = x[n] + w_{\text{baseline}}[n] + w_{\text{powerline}}[n] + w_{\text{EMG}}[n]$$

### A. Baseline Wander (Respiration)
Low-frequency drift ($< 0.5\text{ Hz}$) caused by patient thoracic volume changes during breathing:
$$w_{\text{baseline}}[n] = A_{\text{bw}} \sin(2\pi f_{\text{resp}} n T_s) + 0.3 A_{\text{bw}} \cos(2\pi \cdot 0.1 \cdot n T_s), \quad f_{\text{resp}} \approx 0.25\text{ Hz}$$

### B. Powerline Hum (50/60 Hz)
Electromagnetic induction from mains electricity and capacitive coupling:
$$w_{\text{powerline}}[n] = A_{\text{pl}} \sin(2\pi f_0 n T_s) + 0.25 A_{\text{pl}} \sin(2\pi \cdot 2f_0 n T_s), \quad f_0 \in \{50\text{ Hz}, 60\text{ Hz}\}$$

### C. Electromyographic (EMG) Muscle Tremor
Modeled as Additive White Gaussian Noise (AWGN):
$$w_{\text{EMG}}[n] \sim \mathcal{N}(0, \sigma^2)$$

### D. Quantitative Performance Metrics
As defined in **Lab 2 Section 12**:
$$\text{MSE} = \frac{1}{N} \sum_{n=1}^{N} \left(x[n] - \hat{x}[n]\right)^2, \quad \text{RMSE} = \sqrt{\text{MSE}}$$

$$\text{SNR}_{\text{dB}} = 10 \log_{10} \left( \frac{\sum_{n=1}^N x^2[n]}{\sum_{n=1}^N (x[n] - \hat{x}[n])^2} \right)$$

$$\Delta\text{SNR}_{\text{dB}} = \text{SNR}_{\text{filtered}} - \text{SNR}_{\text{noisy}}$$

---

## 3. Digital Filter Design & Zero-Phase Filtering ([Lab 3](file:///home/amin/My%20folders/University%20files/DSP/Section/Lab%203_Digital_Filters.ipynb))

### A. Butterworth Bandpass (Second-Order Sections)
A Butterworth filter provides a maximally flat magnitude response in the passband with no ripple:
$$|H(j\omega)|^2 = \frac{1}{1 + \left(\frac{\omega}{\omega_c}\right)^{2N}}$$

To prevent numerical instability caused by coefficient quantization in high-order polynomials, the filter is factored into cascaded Second-Order Sections (SOS):
$$H(z) = \prod_{k=1}^K \frac{b_{0k} + b_{1k}z^{-1} + b_{2k}z^{-2}}{1 + a_{1k}z^{-1} + a_{2k}z^{-2}}$$

### B. Zero-Phase Filtering (`sosfiltfilt`)
Standard recursive IIR filters introduce a non-linear phase response $\theta(\omega)$, causing a frequency-dependent group delay $\tau_g(\omega) = -\frac{d\theta(\omega)}{d\omega}$. In electrocardiography, non-linear phase delay distorts the ST-segment and shifts the temporal apex of the R-peak, skewing RR-intervals!

To achieve **zero phase distortion**, we perform bidirectional forward-backward filtering:
1. Filter $x[n]$ forward: $v[n] = x[n] * h[n] \implies V(e^{j\omega}) = X(e^{j\omega}) H(e^{j\omega})$
2. Time-reverse $v[n]$: $w[n] = v[-n] \implies W(e^{j\omega}) = V(e^{-j\omega}) = X(e^{-j\omega}) H(e^{-j\omega})$
3. Filter $w[n]$ forward: $u[n] = w[n] * h[n] \implies U(e^{j\omega}) = W(e^{j\omega}) H(e^{j\omega})$
4. Time-reverse $u[n]$: $y[n] = u[-n] \implies Y(e^{j\omega}) = U(e^{-j\omega}) = X(e^{j\omega}) |H(e^{j\omega})|^2$

Because $|H(e^{j\omega})|^2$ is strictly real and non-negative, the overall phase is identically zero: $\angle Y(e^{j\omega}) = \angle X(e^{j\omega}) + 0 \equiv \angle X(e^{j\omega})$.

### C. IIR Notch Filter
An Infinite Impulse Response (IIR) notch filter at frequency $\omega_0 = 2\pi f_0 / f_s$ with quality factor $Q$:
$$H_{\text{notch}}(z) = \frac{1 - 2\cos(\omega_0)z^{-1} + z^{-2}}{1 - 2r\cos(\omega_0)z^{-1} + r^2 z^{-2}}, \quad \text{where } r \approx 1 - \frac{\pi B}{f_s}$$

---

## 4. QRS Feature Extraction & Pan-Tompkins Algorithm ([Lab 4](file:///home/amin/My%20folders/University%20files/DSP/Section/DSP_Lab%204_Time_Frequency_Features.ipynb))

The algorithmic R-peak detection follows the Pan-Tompkins methodology:
1. **Bandpass filtering (5–18 Hz):** Maximizes QRS energy while attenuating P/T waves and 50 Hz hum.
2. **Five-point numerical differentiation:**
   $$y_d[n] = \frac{1}{8T_s} \left( 2x[n] + x[n-1] - x[n-3] - 2x[n-4] \right)$$
   This accentuates the steep slope of the ventricular QRS complex.
3. **Non-linear squaring:**
   $$y_s[n] = \left(y_d[n]\right)^2$$
   Makes all values non-negative and non-linearly amplifies high-frequency energy.
4. **Moving Window Integration:**
   $$y_i[n] = \frac{1}{W} \sum_{k=0}^{W-1} y_s[n - k], \quad W \approx 0.15 \cdot f_s \approx 54\text{ samples (150 ms)}$$
5. **Adaptive Thresholding with Refractory Period:** Peak detection enforces a physiological refractory window $\Delta t_{\text{refractory}} \ge 250\text{ ms}$, preventing false double-triggers on the same cardiac contraction.

---

## 5. Heart Rate Variability (HRV) Metrics

Given detected R-peak timestamps $\{R_1, R_2, \dots, R_M\}$, the sequence of inter-beat intervals is:
$$\text{RR}_i = R_{i+1} - R_i \quad (\text{seconds or milliseconds})$$

1. **Mean Heart Rate (BPM):**
   $$\text{BPM} = \frac{60}{\frac{1}{M-1} \sum_{i=1}^{M-1} \text{RR}_i}$$
2. **SDNN (Standard Deviation of NN intervals):** Reflects total autonomic variability:
   $$\text{SDNN} = \sqrt{\frac{1}{M-2} \sum_{i=1}^{M-1} \left( \text{RR}_i - \overline{\text{RR}} \right)^2}$$
3. **RMSSD (Root Mean Square of Successive Differences):** Primary clinical index of parasympathetic activity and rhythm regularity:
   $$\text{RMSSD} = \sqrt{\frac{1}{M-2} \sum_{i=1}^{M-2} \left( \text{RR}_{i+1} - \text{RR}_i \right)^2}$$
4. **pNN50:** Proportion of interval pairs differing by $> 50\text{ ms}$:
   $$\text{pNN50} = \frac{\sum_{i=1}^{M-2} \mathbb{I}(|\text{RR}_{i+1} - \text{RR}_i| > 50\text{ ms})}{M - 2} \times 100\%$$

---

## 6. Machine Learning Decision Logic ([Lab 4 Section 5](file:///home/amin/My%20folders/University%20files/DSP/Section/DSP_Lab%204_Time_Frequency_Features.ipynb))

Following the design in Lab 4 Section 5, features extracted from windowed segments populate an 8-dimensional feature vector:
$$\mathbf{f} = \begin{bmatrix} \text{BPM}, & \text{SDNN}, & \text{RMSSD}, & \text{pNN50}, & \text{RMS}, & \text{ZCR}, & f_{\text{dom}}, & f_{\text{centroid}} \end{bmatrix}^T$$

A shallow `DecisionTreeClassifier` (depth $\le 4$) maps $\mathbf{f}$ to diagnostic labels:
- **0: Normal Sinus Rhythm** ($60 \le \text{BPM} \le 100$, $\text{RMSSD} < 65\text{ ms}$)
- **1: Sinus Bradycardia** ($\text{BPM} < 60$)
- **2: Sinus Tachycardia** ($\text{BPM} > 100$)
- **3: Cardiac Arrhythmia / PVCs** ($\text{RMSSD} \ge 65\text{ ms}$, high RR variance)
