# Smart IoT-Enabled Acoustic Pipeline Leak Detection and Localization System

Real-time pipeline leak detection, burst TDOA localization, and distance-normalized acoustic clarity monitoring powered by an ESP32 edge node and a clean light-mode Streamlit dashboard.

## System Overview

- **Edge Hardware:**
  - **ESP32** microcontroller streaming telemetry over UART (`COM5`, `115200` baud)
  - **Dual PZT Piezoelectric Sensors** mounted on the PVC pipe:
    - **Sensor 32 (PZT 1):** `5 cm` to the right of the Tap / Valve (`0 cm`)
    - **Sensor 34 (PZT 2):** `15 cm` to the right of the Tap / Valve (sensor spacing `L = 10 cm`, default PVC wave speed `c = 400 m/s`)
  - **INMP441 I2S MEMS Microphone** positioned at `x = 0 cm`, radial offset `y = 3 cm` from the pipe
- **Edge DSP (ESP32):**
  - 128-point Edge FFT extracting Mid (`375-875 Hz`) and Hiss (`1-4 kHz`) acoustic bands alongside `MIC_RMS` and `dB`
  - Skew-compensated burst Time Difference of Arrival (`TDOA_us`) and cross-correlation (`Corr`)
  - Backward-compatible UART parser supporting both 6-feature and 8-feature TDOA packets:
    ```text
    PZT1(32): <val> | PZT2(34): <val> || MIC_RMS: <val> | dB: <val> | Mid(375-875Hz): <val> | Hiss(1-4kHz): <val> || TDOA_us: <val> | Corr: <val>
    ```
- **20-Second Motor-Adaptive Machine Learning:**
  - **1. Train Normal (20s):** Fits an `IsolationForest` baseline on normal motor-ON readings and computes automatic noise ceilings (`P95 + margin * max(std, 5.0)`).
  - **2. Train Leak (20s) (Optional):** Fits a supervised `RandomForestClassifier` (`n_estimators=100`, `max_depth=6`, triggering alerts at probability >= `0.65`).
  - **2-Frame Temporal Debouncing:** Rejects transient single-frame knocks before raising a leak alert.
  - **Off-Pipe Noise Filtering:** Ignores external room noise when airborne hiss spikes without PZT vibration or TDOA confirmation.
- **Spatial Localization & Distance-Normalized Clarity:**
  - Estimates leak coordinate `x_cm` from smoothed TDOA (`Corr >= 0.25`), locking to the Tap zone (`0 - 5 cm`) when waves hit Sensor 32 first by >= 80% of sensor spacing.
  - Computes distance to Sensor 32, Sensor 34, and the INMP441 microphone (`d_mic = hypot(x_cm - mic_x, mic_y)`).
  - Computes distance-normalized acoustic clarity: `L_true = dB + 20 * log10(d_mic / d_ref)` (`d_ref = 10 cm`).

## Project Structure

- `leak_dashboard.py` — Streamlit live monitoring dashboard (`@st.fragment(run_every="300ms")`)
- `.streamlit/config.toml` — Clean light-theme configuration
- `requirements.txt` — Python dependencies
- `.gitignore` — Excludes virtual environments, bytecode caches, and local OS/env files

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
4. Select the ESP32 serial port (default `COM5` at `115200` baud), click **Connect**, run **1. Train Normal (20s)** with the motor on and tap closed, and optionally run **2. Train Leak (20s)** with a simulated leak.
