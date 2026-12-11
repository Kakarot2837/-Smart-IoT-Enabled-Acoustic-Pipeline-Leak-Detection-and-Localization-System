# Smart IoT-Enabled Acoustic Pipeline Leak Detection and Localization System

Real-time pipeline leak detection, voice-rejected INMP441 acoustic monitoring, and Sensor 32 vs Sensor 34 distance comparison powered by an ESP32 edge node and a native Streamlit dashboard.

## System Overview

- **Edge Hardware:**
  - **ESP32** microcontroller streaming telemetry over UART (`COM5`, `115200` baud)
  - **Dual PZT Piezoelectric Sensors** mounted on the PVC pipe:
    - **Sensor 32 (PZT 1):** `5 cm` to the right of the Tap / Valve
    - **Sensor 34 (PZT 2):** `15 cm` to the right of the Tap / Valve (`10 cm` sensor spacing, default PVC wave speed `400 m/s`)
  - **INMP441 I2S MEMS Microphone** capturing airborne acoustic bands (`MIC_RMS`, `dB`, `Mid_Hz`, and high-frequency `Hiss_Hz`)
- **Backward-Compatible UART Telemetry:**
  - Supports both `Hiss(1-4kHz)` and high-frequency `Hiss(3.5-7.5kHz)` packets, any `Mid(...)` band label, and optional `TDOA_us` / `Corr` fields:
    ```text
    PZT1(32): <val> | PZT2(34): <val> || MIC_RMS: <val> | dB: <val> | Mid(<band>): <val> | Hiss(<band>): <val> || TDOA_us: <val> | Corr: <val>
    ```
- **Spike-Proof Baseline & Voice-Rejection Filtering:**
  - **1. Train Normal (20s):** Computes Median + MAD (`1.4826 * MAD`) robust baselines with per-feature std floors (`[1.5, 1.5, 5.0, 0.5, 1.5, 1.5]`) and fits an `IsolationForest` model.
  - **2. Train Leak (20s) (Optional):** Fits a supervised `RandomForestClassifier` (`n_estimators=100`, `max_depth=6`).
  - **Hiss-to-Voice Ratio & dB Steadiness Check:** Rejects speech bursts and room noise when PZTs are quiet and either unsmoothed 8-frame `dB` jitter exceeds `Max Speech Jitter` (default `2.5 dB`) or `Mid_Hz` rises with `Hiss/Voice < 0.85 * baseline_ratio`.
  - **Dual Confirmation Paths + Hysteresis:** Fast `2`-frame confirmation for cross-modal Mic + PZT (or supervised RF without voice noise), `6`-frame sustained confirmation (default) for steady high-frequency mic-only leaks, and `2`-frame release hysteresis.
- **Sensor 32 vs Sensor 34 Comparison:**
  - Compares Sensor 32 and Sensor 34 using unsmoothed TDOA when `Corr >= 0.25` and smoothed PZT1 vs PZT2 amplitude ratio otherwise.
- **Neutral Slate Dashboard UI:**
  - Configured via `.streamlit/config.toml` (`backgroundColor = "#f1f5f9"`, `secondaryBackgroundColor = "#e2e8f0"`, `textColor = "#1e293b"`, `primaryColor = "#2563eb"`) using native Streamlit widgets (`st.sidebar`, `st.metric`, `st.dataframe`, `st.line_chart`).

## Project Structure

- `leak_dashboard.py` — Streamlit live monitoring dashboard (`@st.fragment(run_every="300ms")`)
- `.streamlit/config.toml` — Neutral slate light-theme configuration
- `requirements.txt` — Python dependencies (`streamlit`, `pyserial`, `numpy`, `pandas`, `scikit-learn`)
- `.gitignore` — Excludes `venv/`, `.venv/`, `__pycache__/`, `*.pyc`, `.env`, and `.DS_Store`

## Running the Dashboard

1. Create and activate a virtual environment (optional):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch Streamlit:
   ```powershell
   streamlit run leak_dashboard.py
   ```
4. Configure the ESP32 serial port in the sidebar (default `COM5` at `115200` baud), click **Connect**, run **1. Train Normal (20s)** with the motor on and tap closed, and optionally run **2. Train Leak (20s)** with a simulated leak.
