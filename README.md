

# ⚡ NexaWatt
## Intelligent Audio Interference Suppression

**SiliconSprint 2.0 | Signal Processing Track**

NexaWatt is an audio signal-processing project designed to suppress unwanted interference while preserving useful audio information. The project explores two approaches: blind audio enhancement in Phase 1 and reference-assisted adaptive interference cancellation in Phase 2.

---

## 🎯 Project Objective

Audio signals can contain unwanted interference that changes over time. Removing this interference without damaging the desired signal is a challenging signal-processing problem.

Our objective is to develop a system that:

- Reduces unwanted audio interference.
- Preserves useful signal information.
- Adapts to different interference conditions.
- Evaluates performance using SNR improvement and processing latency.

## 🧠 Our Approach

### Phase 1 — Blind Audio Enhancement

Phase 1 focuses on reducing interference using signal-processing techniques without relying on an additional reference signal.

**Processing stages:**

1. **Impulse Suppression:** Detects and reduces sudden signal disturbances using local median filtering.
2. **Tonal Interference Suppression:** Uses STFT-based analysis to attenuate persistent narrowband interference.
3. **Broadband Noise Reduction:** Applies noise estimation and Wiener-style filtering to reduce unwanted broadband components.

**STFT configuration:**
- FFT size: 1024
- Hop size: 256 samples
- Window: Hann

### Phase 2 — Reference-Assisted Interference Suppression

Phase 2 extends the Phase 1 approach by introducing an additional reference signal associated with the interference.

The reference is not assumed to be an exact copy of the noise. Therefore, direct subtraction is avoided.

**Processing stages:**

1. **Reference Relevance Check:** Uses signal coherence to determine whether the reference is sufficiently related to the mixture.
2. **Delay Estimation:** Estimates the relative time delay between the mixture and reference.
3. **Reference Alignment:** Aligns the reference before adaptive processing.
4. **Subband RLS Cancellation:** Uses a complex Recursive Least Squares (RLS) adaptive filter to estimate and suppress reference-related interference.
5. **Post-Processing:** Applies Phase 1 enhancement stages to the residual signal.

If the reference is absent, near-silent, or fails the coherence check, the implementation falls back to the Phase 1 enhancement path.

**RLS configuration:**
- Filter taps: 3
- Forgetting factor: 0.99
- STFT FFT size: 64
- STFT hop size: 32 samples

---

## 🏗️ System Architecture

```text
                 INPUT AUDIO
                      |
              Noisy Mixture
                      |
             +--------+--------+
             |                 |
          PHASE 1           PHASE 2
             |                 |
      Impulse Removal    Reference Signal
             |                 |
      STFT Analysis      Coherence Check
             |                 |
      Tonal Suppression  Delay Estimation
             |                 |
      Wiener Filtering   Reference Alignment
             |                 |
             |             Subband RLS
             |             Cancellation
             |                 |
             |             Residual Signal
             |                 |
             +--------+--------+
                      |
               Audio Output
                      |
              Enhanced Signal
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language |
| NumPy | Numerical computation |
| SciPy | Signal processing and filtering |
| Matplotlib | Optional spectrogram visualization |

---

## 📊 Validation Results

The system was evaluated using the supplied validation datasets.

### Phase 1 Results

| Metric | Result |
|---|---:|
| Validation datapoints | 10 |
| Average SNR improvement | +3.85 dB |

### Phase 2 Results

| Metric | Result |
|---|---:|
| Validation datapoints | 10 |
| Average SNR improvement | +11.35 dB |
| Phase 1-only baseline on Phase 2 dataset | +2.27 dB |
| Positive improvement cases | 10/10 |
| Average processing latency | 559.7 ms |

**Key observation:** On the supplied Phase 2 validation dataset, reference-assisted processing achieved approximately 9.09 dB higher mean SNR improvement than the Phase-1-only baseline.

These results describe the supplied validation datasets and do not guarantee performance on unseen audio.

### Evaluation Metrics

- **SNR Improvement:** Difference between output SNR and input-mixture SNR.
- **Processing Latency:** Time taken by the processing function.
- **Spectrogram Comparison:** Visual comparison of signal frequency content before and after processing.

---

## 📁 Repository Structure

```text
NexaWatt/
│
├── solution_phase_1.py
├── solution_phase_2.py
│
├── requirements_phase_1.txt
├── requirements_phase_2.txt
│
├── technical_report_phase_1.pdf
├── technical_report_phase_2.pdf
│
├── validation_results_phase_1.csv
├── validation_results_phase_2.csv
│
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NexaWatt
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

For Phase 1:

```bash
pip install -r requirements_phase_1.txt
```

For Phase 2:

```bash
pip install -r requirements_phase_2.txt
```

---

## ▶️ Running the Solutions

Both scripts accept a WAV file or a folder containing mixture WAV files.

### Phase 1

```bash
python solution_phase_1.py <dataset_folder> --out results_phase1
```

For a single mixture with a separate clean WAV file:

```bash
python solution_phase_1.py mixture.wav --clean clean.wav --out results_phase1
```

### Phase 2

```bash
python solution_phase_2.py <dataset_folder> --out results_phase2
```

The Phase 2 script searches for matching reference files in the mixture's folder. Reference filenames should contain `ref` or `noise`, and clean target filenames should contain `clean`.

---

## 📈 Generated Outputs

The command-line validation scripts generate:

- Filtered audio WAV files.
- Before-and-after spectrogram images.
- `validation_results.csv` containing SNR and latency measurements.

For Phase 2, the validation CSV also includes the Phase-1-only baseline improvement.

---

## 📋 Input and Output Specifications

The configured audio specification is:

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| Expected duration | 5 seconds |
| Expected samples | 80,000 |
| Channels | Mono |
| Output format | 1-D NumPy array |
| Output data type | float32 |
| Expected amplitude range | -1.0 to +1.0 |

The output is adjusted to match the input length and checked for finite values.

**Important:** Clean audio is used only for offline validation and SNR calculation. It is not passed into the submitted `recover()` processing function.

---

## 🚀 Future Improvements

- Improve robustness across different interference conditions.
- Optimize processing latency.
- Tune adaptive filter parameters.
- Evaluate on additional unseen audio samples.
- Conduct further listening tests and performance comparisons.

---

## 👥 Team NexaWatt

**Team Members**
- Arundhathi R
- Lakshana S

**Hackathon:** SiliconSprint 2.0  
**Track:** Signal Processing

---

## 🙏 Acknowledgement

Developed as part of SiliconSprint 2.0. This project demonstrates the application of digital signal processing and adaptive filtering techniques to audio interference suppression.



