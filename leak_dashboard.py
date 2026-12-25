import re
import time
import serial
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Pipeline Leak Detection Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# PHYSICAL PIPE GEOMETRY & DETECTION CONSTANTS
# =============================================================================
SENSOR_32_CM = 5.0          # Sensor 32 (PZT 1) distance to the right of Tap
SENSOR_34_CM = 15.0         # Sensor 34 (PZT 2) distance to the right of Tap
SENSOR_SPACING_CM = 10.0    # Nominal spacing L between Sensor 32 and Sensor 34
PVC_WAVE_SPEED_MS = 400.0   # Default acoustic wave velocity in PVC pipe (m/s)
DEFAULT_CORR_GATE = 0.25    # Minimum cross-correlation required for TDOA lock

DEFAULT_COM_PORT = "COM5"
DEFAULT_BAUD_RATE = 115200
TRAIN_SECONDS = 20.0
HISTORY_MAX_ROWS = 80
TDOA_WINDOW_ROWS = 8
TAP_ZONE_LOCK_RATIO = 0.80
CHOP_WINDOW_ROWS = 6
RF_SMOOTH_WINDOW = 3
CLEAR_NORMAL_FRAMES = 2
DEFAULT_SMOOTH_WINDOW = 3

FEATURES = ["PZT1", "PZT2", "MIC_RMS", "dB", "Mid_Hz", "Hiss_Hz"]
ALL_COLS = FEATURES + ["TDOA_us", "Corr"]
MIN_FEATURE_STD = np.array([1.5, 1.5, 5.0, 0.5, 1.5, 1.5])

SENSITIVITY_PRESETS = {
    "Ultra (Micro-Leaks)": {
        "margin": 0.9,
        "min_db_rise": 1.2,
        "mic_persist": 2,
        "rf_thresh": 0.45,
        "max_chop": 3.0,
    },
    "High (Small Leaks)": {
        "margin": 1.2,
        "min_db_rise": 1.8,
        "mic_persist": 3,
        "rf_thresh": 0.52,
        "max_chop": 2.4,
    },
    "Balanced (Noisy Room)": {
        "margin": 1.6,
        "min_db_rise": 2.8,
        "mic_persist": 5,
        "rf_thresh": 0.60,
        "max_chop": 1.8,
    },
}
DEFAULT_SENSITIVITY_MODE = "High (Small Leaks)"

LINE_PATTERN = re.compile(
    r"PZT1\(32\):\s*([\d.]+)\s*\|\s*PZT2\(34\):\s*([\d.]+)\s*\|\|\s*"
    r"MIC_RMS:\s*([\d.]+)\s*\|\s*dB:\s*([\d.]+)\s*\|\s*"
    r"Mid\([^)]+\):\s*([\d.]+)\s*\|\s*Hiss\([^)]+\):\s*([\d.]+)"
    r"(?:\s*\|\|\s*TDOA_us:\s*([-\d.]+)\s*\|\s*Corr:\s*([\d.]+))?"
)


def init_session_state() -> None:
    """Initialize persistent dashboard session state once."""
    preset = SENSITIVITY_PRESETS[DEFAULT_SENSITIVITY_MODE]
    defaults = {
        "ser": None,
        "com_port": DEFAULT_COM_PORT,
        "baud_rate": DEFAULT_BAUD_RATE,
        "conn_error": "",
        "history": pd.DataFrame(columns=ALL_COLS),
        "train_mode": None,        # None | "normal" | "leak"
        "train_start": 0.0,
        "normal_data": [],
        "leak_data": [],
        "rf_model": None,
        "auto_thresholds": None,
        "rf_prob_history": [],
        "is_leaking": False,
        "rf_streak": 0,
        "cross_streak": 0,
        "pzt_streak": 0,
        "mic_streak": 0,
        "clear_streak": 0,
        "last_leak_reasons": "",
        "mic_dead": False,
        "last_valid_x_cm": SENSOR_32_CM,
        "s32_cm": SENSOR_32_CM,
        "s34_cm": SENSOR_34_CM,
        "wave_speed_ms": PVC_WAVE_SPEED_MS,
        "corr_gate": DEFAULT_CORR_GATE,
        "smooth_window": DEFAULT_SMOOTH_WINDOW,
        "sensitivity_mode": DEFAULT_SENSITIVITY_MODE,
        "margin": preset["margin"],
        "min_db_rise": preset["min_db_rise"],
        "mic_persist": preset["mic_persist"],
        "rf_thresh": preset["rf_thresh"],
        "max_chop": preset["max_chop"],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_sensitivity_preset() -> None:
    """Sync manual override sliders when the user changes Sensitivity Mode."""
    preset = SENSITIVITY_PRESETS[st.session_state.sensitivity_mode]
    for key, val in preset.items():
        st.session_state[key] = val


def reset_calibration() -> None:
    """Clear calibration buffers, models, and all detection hysteresis counters."""
    st.session_state.normal_data = []
    st.session_state.leak_data = []
    st.session_state.rf_model = None
    st.session_state.auto_thresholds = None
    st.session_state.train_mode = None
    st.session_state.rf_prob_history = []
    st.session_state.is_leaking = False
    st.session_state.rf_streak = 0
    st.session_state.cross_streak = 0
    st.session_state.pzt_streak = 0
    st.session_state.mic_streak = 0
    st.session_state.clear_streak = 0
    st.session_state.last_leak_reasons = ""
    st.session_state.last_valid_x_cm = float(st.session_state.s32_cm)


def render_sidebar() -> None:
    """Render native Streamlit sidebar for serial connection, training, and tuning."""
    is_connected = st.session_state.ser is not None and st.session_state.ser.is_open

    with st.sidebar:
        st.header("ESP32 Connection")
        st.session_state.com_port = st.text_input("COM Port", value=st.session_state.com_port)
        st.session_state.baud_rate = st.number_input(
            "Baud Rate", value=int(st.session_state.baud_rate), step=9600
        )

        col_conn, col_disc = st.columns(2)
        with col_conn:
            if st.button("Connect", type="primary", width="stretch", disabled=is_connected):
                try:
                    if st.session_state.ser and st.session_state.ser.is_open:
                        st.session_state.ser.close()
                    st.session_state.ser = serial.Serial(
                        st.session_state.com_port,
                        int(st.session_state.baud_rate),
                        timeout=0.05,
                    )
                    st.session_state.ser.reset_input_buffer()
                    st.session_state.conn_error = ""
                    st.rerun()
                except Exception as exc:
                    st.session_state.conn_error = (
                        f"Could not open {st.session_state.com_port}: {exc}"
                    )
        with col_disc:
            if st.button("Disconnect", width="stretch", disabled=not is_connected):
                try:
                    if st.session_state.ser and st.session_state.ser.is_open:
                        st.session_state.ser.close()
                except Exception:
                    pass
                st.session_state.ser = None
                st.rerun()

        if is_connected:
            st.success(f"Connected to {st.session_state.com_port}")
        else:
            st.info("Disconnected")

        if st.session_state.conn_error:
            st.error(st.session_state.conn_error)

        if st.session_state.mic_dead:
            st.warning(
                "Mic reading 0.0 - running in PZT vibration mode; check INMP441 wiring"
            )

        st.divider()
        st.header("20-Sec ML Calibration")
        if st.button("1. Train Normal (20s)", width="stretch"):
            reset_calibration()
            st.session_state.train_mode = "normal"
            st.session_state.train_start = time.time()

        if st.button("2. Train Leak (20s)", width="stretch"):
            st.session_state.leak_data = []
            st.session_state.rf_model = None
            st.session_state.rf_prob_history = []
            st.session_state.train_mode = "leak"
            st.session_state.train_start = time.time()

        if st.button("Reset Calibration", width="stretch"):
            reset_calibration()

        st.divider()
        st.header("Sensitivity & Speech Filter")
        st.selectbox(
            "Sensitivity Mode",
            options=list(SENSITIVITY_PRESETS.keys()),
            key="sensitivity_mode",
            on_change=apply_sensitivity_preset,
        )
        st.slider("Motor Noise Margin (sigma)", 0.5, 3.5, step=0.1, key="margin")
        st.slider("Min Mic dB Rise", 0.5, 6.0, step=0.1, key="min_db_rise")
        st.slider("Mic Persistence Frames", 2, 10, step=1, key="mic_persist")
        st.slider("RF Leak Probability Cutoff", 0.30, 0.85, step=0.02, key="rf_thresh")
        st.slider("Max Speech Choppiness (dB)", 0.5, 6.0, step=0.1, key="max_chop")
        st.slider("Smoothing Window (frames)", 1, 8, step=1, key="smooth_window")

        st.divider()
        st.header("Pipe Sensor Geometry")
        st.session_state.s32_cm = st.number_input(
            "Sensor 32 right of Tap (cm)", 1.0, 2000.0, float(st.session_state.s32_cm), 0.5
        )
        st.session_state.s34_cm = st.number_input(
            "Sensor 34 right of Tap (cm)", 2.0, 2000.0, float(st.session_state.s34_cm), 0.5
        )
        st.session_state.wave_speed_ms = st.slider(
            "PVC Wave Speed (m/s)", 200.0, 650.0, float(st.session_state.wave_speed_ms), 10.0
        )
        st.session_state.corr_gate = st.slider(
            "Min TDOA Correlation Gate", 0.05, 0.80, float(st.session_state.corr_gate), 0.05
        )


def read_all_packets(ser) -> list[list[float]]:
    """Drain waiting serial lines and parse 6-feature or 8-feature telemetry packets."""
    packets = []
    try:
        while ser.in_waiting > 0:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            match = LINE_PATTERN.search(raw)
            if match:
                groups = match.groups()
                base = [float(val) for val in groups[:6]]
                tdoa_us = float(groups[6]) if groups[6] is not None else 0.0
                corr = float(groups[7]) if groups[7] is not None else 0.0
                packets.append(base + [tdoa_us, corr])
    except Exception:
        pass
    return packets


def fit_models() -> None:
    """Compute spike-proof Median+MAD stats and lazy-fit RandomForestClassifier."""
    from sklearn.ensemble import RandomForestClassifier

    if len(st.session_state.normal_data) >= 10:
        x_norm = np.array(st.session_state.normal_data)
        median = np.median(x_norm, axis=0)
        mad = np.median(np.abs(x_norm - median), axis=0)
        robust_sigma = np.maximum(1.4826 * mad, MIN_FEATURE_STD)
        st.session_state.auto_thresholds = {
            "median": median,
            "robust_sigma": robust_sigma,
            "mean": x_norm.mean(axis=0),
            "p95": np.percentile(x_norm, 95, axis=0),
        }

    if len(st.session_state.normal_data) >= 10 and len(st.session_state.leak_data) >= 10:
        x_norm = np.array(st.session_state.normal_data)
        x_leak = np.array(st.session_state.leak_data)
        x_all = np.vstack([x_norm, x_leak])
        y_all = np.array([0] * len(x_norm) + [1] * len(x_leak))
        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        )
        rf.fit(x_all, y_all)
        st.session_state.rf_model = rf


def compute_spatial(history_df: pd.DataFrame, latest_row: pd.Series, hiss_over: bool) -> dict:
    """Compare Sensor 32 and Sensor 34 distances via unsmoothed TDOA or smoothed PZT ratio."""
    x32 = float(st.session_state.s32_cm)
    x34 = float(st.session_state.s34_cm)
    spacing_l = max(abs(x34 - x32), 1.0)
    wave_speed = float(st.session_state.wave_speed_ms)
    gate = float(st.session_state.corr_gate)

    pzt1 = float(latest_row["PZT1"])
    pzt2 = float(latest_row["PZT2"])
    pzt_total = pzt1 + pzt2
    pzt32_share = (pzt1 / pzt_total * 100.0) if pzt_total > 1e-6 else 50.0
    pzt34_share = (pzt2 / pzt_total * 100.0) if pzt_total > 1e-6 else 50.0

    recent = history_df.tail(TDOA_WINDOW_ROWS)
    valid = recent[recent["Corr"] >= gate]
    tdoa_locked = not valid.empty

    if tdoa_locked:
        tdoa_us = float(valid["TDOA_us"].median())
        corr = float(valid["Corr"].median())
        delta_cm = (wave_speed * (tdoa_us * 1e-6)) * 100.0
        mid_x = 0.5 * (x32 + x34)
        direction = 1.0 if x34 >= x32 else -1.0
        x_raw = mid_x - direction * 0.5 * delta_cm

        if delta_cm >= TAP_ZONE_LOCK_RATIO * spacing_l:
            x_cm = 0.0 if hiss_over else float(np.clip(x_raw, 0.0, x32))
        elif delta_cm <= -TAP_ZONE_LOCK_RATIO * spacing_l:
            x_cm = x34
        else:
            x_cm = float(np.clip(x_raw, 0.0, max(x32, x34)))
        method = "TDOA"
        st.session_state.last_valid_x_cm = x_cm
    else:
        tdoa_us = float(latest_row["TDOA_us"])
        corr = float(latest_row["Corr"])
        if pzt_total > 1e-6:
            ratio_34 = pzt2 / pzt_total
            x_cm = float(np.clip(x32 + ratio_34 * (x34 - x32), min(x32, x34), max(x32, x34)))
            method = "PZT Ratio"
        else:
            x_cm = float(st.session_state.last_valid_x_cm)
            method = "Baseline"

    d32 = abs(x_cm - x32)
    d34 = abs(x_cm - x34)
    if abs(d32 - d34) < 0.25:
        closer_sensor = "Equidistant"
    elif d32 < d34:
        closer_sensor = "Sensor 32 (PZT 1)"
    else:
        closer_sensor = "Sensor 34 (PZT 2)"

    return {
        "tdoa_locked": tdoa_locked,
        "tdoa_us": tdoa_us,
        "corr": corr,
        "method": method,
        "d32_cm": d32,
        "d34_cm": d34,
        "closer_sensor": closer_sensor,
        "pzt32_share": pzt32_share,
        "pzt34_share": pzt34_share,
    }


def evaluate_channels(latest: pd.Series, mic_dead: bool) -> dict:
    """Compute Median+MAD cutoffs, raw frame-to-frame dB choppiness, and channel flags."""
    recent_raw_db = st.session_state.history["dB"].tail(CHOP_WINDOW_ROWS)
    db_diffs = recent_raw_db.diff().abs().dropna()
    db_chop = float(db_diffs.mean()) if not db_diffs.empty else 0.0

    th = st.session_state.auto_thresholds
    if th is None:
        return {
            "cutoffs": None,
            "display_cutoffs": None,
            "feature_flags": [False] * len(FEATURES),
            "pzt1_over": False,
            "pzt2_over": False,
            "pzt_over": False,
            "rms_over": False,
            "db_over": False,
            "mid_over": False,
            "hiss_over": False,
            "mic_over": False,
            "db_chop": db_chop,
            "voice_choppy": False,
        }

    median = th["median"]
    robust_sigma = th["robust_sigma"]
    margin = float(st.session_state.margin)
    min_db_rise = float(st.session_state.min_db_rise)
    max_chop = float(st.session_state.max_chop)

    cutoffs = median + margin * robust_sigma
    pzt1_over = bool(latest["PZT1"] > cutoffs[0])
    pzt2_over = bool(latest["PZT2"] > cutoffs[1])
    pzt_over = pzt1_over or pzt2_over

    if mic_dead:
        rms_over = db_over = mid_over = hiss_over = False
    else:
        rms_over = bool(latest["MIC_RMS"] > cutoffs[2])
        db_over = bool((latest["dB"] > cutoffs[3]) or (latest["dB"] >= median[3] + min_db_rise))
        mid_over = bool(latest["Mid_Hz"] > cutoffs[4])
        hiss_over = bool(latest["Hiss_Hz"] > cutoffs[5])

    mic_over = rms_over or db_over or mid_over or hiss_over
    voice_choppy = (not mic_dead) and (not pzt_over) and (not hiss_over) and (db_chop > max_chop)

    display_cutoffs = cutoffs.copy()
    display_cutoffs[3] = min(cutoffs[3], median[3] + min_db_rise)

    return {
        "cutoffs": cutoffs,
        "display_cutoffs": display_cutoffs,
        "feature_flags": [pzt1_over, pzt2_over, rms_over, db_over, mid_over, hiss_over],
        "pzt1_over": pzt1_over,
        "pzt2_over": pzt2_over,
        "pzt_over": pzt_over,
        "rms_over": rms_over,
        "db_over": db_over,
        "mid_over": mid_over,
        "hiss_over": hiss_over,
        "mic_over": mic_over,
        "db_chop": db_chop,
        "voice_choppy": voice_choppy,
    }


def evaluate_detection(
    latest: pd.Series, spatial: dict, flags: dict, mic_dead: bool
) -> tuple[str, str, str, float | None]:
    """Evaluate 4 detection paths with anti-flicker release hysteresis."""
    x_live = latest[FEATURES].values.astype(float).reshape(1, -1)
    mode_note = f"Mode: {st.session_state.sensitivity_mode}"

    smooth_rf_prob = None
    rf_hit = False
    if st.session_state.rf_model is not None:
        raw_prob = float(st.session_state.rf_model.predict_proba(x_live)[0][1])
        st.session_state.rf_prob_history = (
            st.session_state.rf_prob_history + [raw_prob]
        )[-RF_SMOOTH_WINDOW:]
        smooth_rf_prob = float(np.mean(st.session_state.rf_prob_history))
        rf_thresh = float(st.session_state.rf_thresh)
        rf_hit = (smooth_rf_prob >= rf_thresh) and (not flags["voice_choppy"])

    th = st.session_state.auto_thresholds
    if th is None and st.session_state.rf_model is None:
        st.session_state.is_leaking = False
        st.session_state.rf_streak = 0
        st.session_state.cross_streak = 0
        st.session_state.pzt_streak = 0
        st.session_state.mic_streak = 0
        st.session_state.clear_streak = 0
        return (
            "info",
            "Calibration Needed",
            "Turn the motor ON with the tap closed, then click 1. Train Normal (20s) in the sidebar.",
            smooth_rf_prob,
        )

    # Path 1: Supervised RandomForest (2 frames)
    st.session_state.rf_streak = st.session_state.rf_streak + 1 if rf_hit else 0

    # Path 2: Cross-Modal Mic + PZT (2 frames)
    path2_raw = flags["mic_over"] and flags["pzt_over"]
    st.session_state.cross_streak = st.session_state.cross_streak + 1 if path2_raw else 0

    # Path 3: Sustained PZT Vibration (3 frames; works even when mic is quiet or dead)
    path3_raw = False
    if th is not None:
        strong_margin = float(st.session_state.margin) + 0.5
        strong_pzt = th["median"][:2] + strong_margin * th["robust_sigma"][:2]
        path3_raw = (
            (flags["pzt1_over"] and flags["pzt2_over"])
            or (float(latest["PZT1"]) > strong_pzt[0])
            or (float(latest["PZT2"]) > strong_pzt[1])
        )
    st.session_state.pzt_streak = st.session_state.pzt_streak + 1 if path3_raw else 0

    # Path 4: Sustained Mic Small Leak (mic_persist frames)
    path4_raw = (
        (not mic_dead)
        and (not flags["voice_choppy"])
        and (
            flags["hiss_over"]
            or (flags["db_over"] and (flags["mid_over"] or flags["rms_over"]))
        )
    )
    st.session_state.mic_streak = st.session_state.mic_streak + 1 if path4_raw else 0

    mic_persist = int(st.session_state.mic_persist)
    active_paths = []
    if st.session_state.rf_streak >= 2:
        active_paths.append(f"RF ({smooth_rf_prob * 100:.0f}%)")
    if st.session_state.cross_streak >= 2:
        active_paths.append("Cross-Modal Mic+PZT")
    if st.session_state.pzt_streak >= 3:
        active_paths.append("Sustained PZT")
    if st.session_state.mic_streak >= mic_persist:
        active_paths.append("Sustained Mic")

    any_raw = rf_hit or path2_raw or path3_raw or path4_raw
    if active_paths:
        st.session_state.is_leaking = True
        st.session_state.clear_streak = 0
        st.session_state.last_leak_reasons = ", ".join(active_paths)
    elif any_raw:
        st.session_state.clear_streak = 0
    else:
        st.session_state.clear_streak += 1
        if st.session_state.is_leaking and st.session_state.clear_streak >= CLEAR_NORMAL_FRAMES:
            st.session_state.is_leaking = False

    if st.session_state.is_leaking:
        body = (
            f"Path: {st.session_state.last_leak_reasons} | Method: {spatial['method']} | "
            f"Closer: {spatial['closer_sensor']} | dB Chop: {flags['db_chop']:.2f} | {mode_note}"
        )
        return "error", "LEAK DETECTED", body, smooth_rf_prob

    if flags["voice_choppy"] and (flags["mic_over"] or smooth_rf_prob is not None):
        body = (
            f"Choppy speech / transient noise ignored "
            f"(dB chop {flags['db_chop']:.2f} > {float(st.session_state.max_chop):.1f}) | {mode_note}"
        )
    elif mic_dead:
        body = f"Monitoring in PZT vibration mode (INMP441 mic offline) | {mode_note}"
    else:
        body = f"All sensors within calibrated baseline | {mode_note}"

    return "success", "NORMAL - No Leak Detected", body, smooth_rf_prob


def render_status_banner(level: str, title: str, body: str) -> None:
    """Render a native Streamlit alert banner."""
    if level == "error":
        st.error(body, title=title)
    elif level == "success":
        st.success(body, title=title)
    elif level == "warning":
        st.warning(body, title=title)
    else:
        st.info(body, title=title)


def render_metrics_and_comparison(
    latest: pd.Series,
    spatial: dict,
    flags: dict,
    smoothed_df: pd.DataFrame,
    smooth_rf_prob: float | None,
) -> None:
    """Render metric rows, Sensor 32 vs 34 table, Live Trigger Check, and line charts."""
    th = st.session_state.auto_thresholds
    db_delta = f"{latest['dB'] - th['median'][3]:+.1f} dB vs median" if th is not None else None
    mid_delta = f"{latest['Mid_Hz'] - th['median'][4]:+.1f} vs median" if th is not None else None

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Sensor 32 (PZT 1)", f"{latest['PZT1']:.1f}", border=True, height="stretch")
    r1c2.metric("Sensor 34 (PZT 2)", f"{latest['PZT2']:.1f}", border=True, height="stretch")
    r1c3.metric(
        "Mic Sound Level (dB)",
        f"{latest['dB']:.1f} dB",
        db_delta,
        delta_color="inverse" if db_delta else "off",
        border=True,
        height="stretch",
    )
    r1c4.metric("Hiss Band (High-Freq)", f"{latest['Hiss_Hz']:.1f}", border=True, height="stretch")

    rf_val = f"{smooth_rf_prob * 100:.0f}%" if smooth_rf_prob is not None else "Not Trained"
    rf_delta = (
        f"Cutoff {float(st.session_state.rf_thresh) * 100:.0f}%"
        if smooth_rf_prob is not None
        else "Run 1 & 2 to enable"
    )

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric(
        "Mid Band (Voice Range)",
        f"{latest['Mid_Hz']:.1f}",
        mid_delta,
        delta_color="inverse" if mid_delta else "off",
        border=True,
        height="stretch",
    )
    r2c2.metric(
        "dB Chop (Speech Filter)",
        f"{flags['db_chop']:.2f} dB",
        f"Max {float(st.session_state.max_chop):.1f} dB",
        delta_color="off",
        border=True,
        height="stretch",
    )
    r2c3.metric(
        "RF Confidence",
        rf_val,
        rf_delta,
        delta_color="off",
        border=True,
        height="stretch",
    )
    r2c4.metric(
        "Closer Sensor",
        spatial["closer_sensor"],
        f"{spatial['method']} | TDOA {spatial['tdoa_us']:+.0f} us | Corr {spatial['corr']:.2f}",
        delta_color="off",
        border=True,
        height="stretch",
    )

    st.subheader("Sensor 32 vs Sensor 34 Distance Comparison")
    comparison_df = pd.DataFrame({
        "Sensor": ["Sensor 32 (PZT 1)", "Sensor 34 (PZT 2)"],
        "Live Vibration": [round(float(latest["PZT1"]), 1), round(float(latest["PZT2"]), 1)],
        "Vibration Share (%)": [round(spatial["pzt32_share"], 1), round(spatial["pzt34_share"], 1)],
        "Relative Distance Estimate (cm)": [
            round(spatial["d32_cm"], 1),
            round(spatial["d34_cm"], 1),
        ],
        "Status": [
            "Equidistant"
            if spatial["closer_sensor"] == "Equidistant"
            else ("Closer" if spatial["closer_sensor"] == "Sensor 32 (PZT 1)" else "Farther"),
            "Equidistant"
            if spatial["closer_sensor"] == "Equidistant"
            else ("Closer" if spatial["closer_sensor"] == "Sensor 34 (PZT 2)" else "Farther"),
        ],
    })
    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        alt="Comparison of Sensor 32 and Sensor 34 distances and vibration readings",
    )

    if th is not None:
        st.subheader("Live Trigger Check")
        live_vals = latest[FEATURES].values.astype(float)
        disp_cutoffs = flags["display_cutoffs"]
        st.dataframe(
            pd.DataFrame({
                "Feature": FEATURES,
                "Live": np.round(live_vals, 2),
                "Normal Median": np.round(th["median"], 2),
                "Cutoff": np.round(disp_cutoffs, 2),
                "Delta vs Median": np.round(live_vals - th["median"], 2),
                "Triggered": ["YES" if trig else "NO" for trig in flags["feature_flags"]],
            }),
            width="stretch",
            hide_index=True,
            alt="Live feature values versus calibrated Median+MAD cutoffs",
        )

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            st.subheader("Airborne Sound (INMP441 Mic)")
            st.line_chart(
                smoothed_df[["MIC_RMS", "Mid_Hz", "Hiss_Hz"]],
                height=230,
                alt="Smoothed airborne sound levels from INMP441 microphone",
            )
    with g2:
        with st.container(border=True):
            st.subheader("Pipe Vibration (Sensor 32 & Sensor 34)")
            st.line_chart(
                smoothed_df[["PZT1", "PZT2"]],
                height=230,
                alt="Smoothed pipe vibration levels from Sensor 32 and Sensor 34",
            )


def handle_calibration_timer() -> None:
    """Update the 20-second calibration timer and fit models on completion."""
    if st.session_state.train_mode is None:
        return

    elapsed = time.time() - st.session_state.train_start
    remaining = max(0.0, TRAIN_SECONDS - elapsed)
    if elapsed >= TRAIN_SECONDS:
        fit_models()
        st.session_state.train_mode = None
        return

    if st.session_state.train_mode == "normal":
        title = f"Training Normal Baseline - {remaining:.1f}s remaining"
        count = len(st.session_state.normal_data)
        st.warning(f"Motor ON, Tap Closed | {count} sensor readings collected", title=title)
    else:
        title = f"Training Leak Signature - {remaining:.1f}s remaining"
        count = len(st.session_state.leak_data)
        st.warning(f"Motor ON, Tap Open | {count} sensor readings collected", title=title)

    st.progress(min(elapsed / TRAIN_SECONDS, 1.0))


@st.fragment(run_every="300ms")
def live_monitor() -> None:
    """Poll ESP32 serial stream every 300ms, smooth features, and render live view."""
    ser = st.session_state.ser
    if ser is None or not ser.is_open:
        st.info(
            "Check the COM Port in the sidebar and click Connect to begin live monitoring.",
            title="Ready to Connect",
        )
        return

    packets = read_all_packets(ser)
    if packets:
        new_df = pd.DataFrame(packets, columns=ALL_COLS)
        st.session_state.history = pd.concat(
            [st.session_state.history, new_df], ignore_index=True
        ).tail(HISTORY_MAX_ROWS)

    if st.session_state.history.empty:
        handle_calibration_timer()
        st.info("Connected. Waiting for first packet from ESP32...")
        return

    smooth_win = int(st.session_state.smooth_window)
    smoothed_df = st.session_state.history.copy()
    smoothed_df[FEATURES] = (
        smoothed_df[FEATURES].rolling(window=smooth_win, min_periods=1).mean()
    )

    if packets:
        new_smoothed = smoothed_df[FEATURES].tail(min(len(packets), len(smoothed_df))).values.tolist()
        if st.session_state.train_mode == "normal":
            st.session_state.normal_data.extend(new_smoothed)
        elif st.session_state.train_mode == "leak":
            st.session_state.leak_data.extend(new_smoothed)

    handle_calibration_timer()

    latest = smoothed_df.iloc[-1]
    mic_dead = bool(latest["MIC_RMS"] < 0.5 and latest["dB"] < 1.0)
    st.session_state.mic_dead = mic_dead
    if mic_dead:
        st.warning(
            "Mic reading 0.0 - running in PZT vibration mode; check INMP441 wiring",
            title="INMP441 Mic Offline",
        )

    flags = evaluate_channels(latest, mic_dead)
    spatial = compute_spatial(smoothed_df, latest, flags["hiss_over"])

    smooth_rf_prob = None
    if st.session_state.train_mode is None:
        level, title, body, smooth_rf_prob = evaluate_detection(
            latest, spatial, flags, mic_dead
        )
        render_status_banner(level, title, body)

    render_metrics_and_comparison(latest, spatial, flags, smoothed_df, smooth_rf_prob)


init_session_state()
render_sidebar()

st.title("Pipeline Leak Detection Monitor")
st.caption(
    f"Sensor 32 at {st.session_state.s32_cm:.0f} cm right | "
    f"Sensor 34 at {st.session_state.s34_cm:.0f} cm right | "
    f"Sensor spacing L = {abs(st.session_state.s34_cm - st.session_state.s32_cm):.1f} cm"
)

live_monitor()
