# Smart IoT-Enabled Acoustic Pipeline Leak Detection and Localization System

Real-time pipeline leak detection, Sensor 32 vs Sensor 34 distance comparison, and distance-normalized acoustic clarity monitoring powered by an ESP32 edge node and a native Streamlit dashboard.

## System Overview

- **Edge Hardware:**
  - **ESP32** microcontroller streaming telemetry over UART (`COM5`, `115200` baud)
  - **Dual PZT Piezoelectric Sensors** mounted on the PVC pipe:
    - **Sensor 32 (PZT 1):** `5 cm` to the right of the Tap / Valve (`0 cm`)
    - **Sensor 34 (PZT 2):** `15 cm` to the right of the Tap / Valve (`10 cm` sensor spacing, default PVC wave speed `400 m/s`)
  - **INMP441 I2S MEMS Microphone** positioned at `x = 0 cm`, radial offset `y = 3 cm` from the pipe
- **Edge DSP & UART Telemetry:**
  - 128-point Edge FFT extracting Mid (`375-875 Hz`) and Hiss (`1-4 kHz`) acoustic bands alongside `MIC_RMS` and `dB`
  - Burst Time Difference of Arrival (`TDOA_us`) and cross-correlation (`Corr`)
  - Backward-compatible regex parser supporting both 6-feature and 8-feature serial packets:
    ```text
    PZT1(32): <val> | PZT2(34): <val> || MIC_RMS: <val> | dB: <val> | Mid(375-875Hz): <val> | Hiss(1-4kHz): <val> || TDOA_us: <val> | Corr: <val>
    ```
- **20-Second Motor-Adaptive Machine Learning:**
  - **1. Train Normal (20s):** Fits an `IsolationForest` baseline on normal motor-ON readings and computes auto thresholds (`P95 + margin * max(std, 5.0)`).
  - **2. Train Leak (20s) (Optional):** Fits a supervised `RandomForestClassifier` (`n_estimators=100`, `max_depth=6`, triggering alerts at probability >= `0.65`).
  - **2-Frame Temporal Debouncing:** Rejects transient single-frame knocks before raising a leak alert.
  - **Off-Pipe Noise Filtering:** Ignores external room noise when airborne hiss spikes without PZT vibration or TDOA confirmation.
- **Sensor Distance Comparison & Acoustic Clarity:**
  - Estimates leak position from the tap using smoothed TDOA when `Corr >= 0.25` (locking to the `0 - 5 cm` tap zone when Sensor 32 receives the signal first by >= 80% of sensor spacing), and falls back to the PZT1 vs PZT2 amplitude ratio otherwise.
  - Reports estimated leak distance from the tap, distance to Sensor 32, distance to Sensor 34, which sensor is closer, distance to the mic (`d_mic = hypot(x_cm - mic_x, mic_y)`), and distance-normalized clarity (`L_true = dB + 20 * log10(d_mic / d_ref)`, `d_ref = 10 cm`).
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
