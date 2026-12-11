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
TAP_POS_CM = 0.0            # Tap / Valve reference origin (0 cm)
SENSOR_32_CM = 5.0          # Sensor 32 (PZT 1) distance to the right of Tap
SENSOR_34_CM = 15.0         # Sensor 34 (PZT 2) distance to the right of Tap
SENSOR_SPACING_CM = 10.0    # Nominal spacing L between Sensor 32 and Sensor 34
PVC_WAVE_SPEED_MS = 400.0   # Default acoustic wave velocity in PVC pipe (m/s)
MIC_X_CM = 0.0              # INMP441 microphone position along pipe from Tap
MIC_Y_CM = 3.0              # INMP441 microphone radial offset from pipe wall
CLARITY_REF_CM = 10.0       # Reference distance d_ref for normalized clarity (cm)
DEFAULT_CORR_GATE = 0.25    # Minimum cross-correlation required for TDOA lock
DEFAULT_MARGIN_SIGMA = 2.0  # Safety margin multiplier above baseline std dev

DEFAULT_COM_PORT = "COM5"
DEFAULT_BAUD_RATE = 115200
TRAIN_SECONDS = 20.0
HISTORY_MAX_ROWS = 80
TDOA_WINDOW_ROWS = 8
TAP_ZONE_LOCK_RATIO = 0.80
RF_LEAK_PROB_THRESHOLD = 0.65
DEBOUNCE_FRAMES = 2

FEATURES = ["PZT1", "PZT2", "MIC_RMS", "dB", "Mid_Hz", "Hiss_Hz"]
ALL_COLS = FEATURES + ["TDOA_us", "Corr"]

# Parses both 6-feature packets and 8-feature TDOA packets (TDOA_us and Corr optional)
LINE_PATTERN = re.compile(
    r"PZT1\(32\):\s*([\d.]+)\s*\|\s*PZT2\(34\):\s*([\d.]+)\s*\|\|\s*"
    r"MIC_RMS:\s*([\d.]+)\s*\|\s*dB:\s*([\d.]+)\s*\|\s*"
    r"Mid\(375-875Hz\):\s*([\d.]+)\s*\|\s*Hiss\(1-4kHz\):\s*([\d.]+)"
    r"(?:\s*\|\|\s*TDOA_us:\s*([-\d.]+)\s*\|\s*Corr:\s*([\d.]+))?"
)


def init_session_state() -> None:
    """Initialize persistent dashboard session state once."""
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
        "iso_model": None,
        "rf_model": None,
        "auto_thresholds": None,
        "leak_streak": 0,
        "last_valid_x_cm": TAP_POS_CM,
        "s32_cm": SENSOR_32_CM,
        "s34_cm": SENSOR_34_CM,
        "mic_x_cm": MIC_X_CM,
        "mic_y_cm": MIC_Y_CM,
        "d_ref_cm": CLARITY_REF_CM,
        "wave_speed_ms": PVC_WAVE_SPEED_MS,
        "margin": DEFAULT_MARGIN_SIGMA,
        "corr_gate": DEFAULT_CORR_GATE,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_calibration() -> None:
    """Clear calibration buffers, trained models, and leak streak."""
    st.session_state.normal_data = []
    st.session_state.leak_data = []
    st.session_state.iso_model = None
    st.session_state.rf_model = None
    st.session_state.auto_thresholds = None
    st.session_state.train_mode = None
    st.session_state.leak_streak = 0
    st.session_state.last_valid_x_cm = TAP_POS_CM


def render_sidebar() -> None:
    """Render native Streamlit sidebar for serial connection, training, and geometry."""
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

        st.divider()
        st.header("20-Sec ML Calibration")
        if st.button("1. Train Normal (20s)", width="stretch"):
            reset_calibration()
            st.session_state.train_mode = "normal"
            st.session_state.train_start = time.time()

        if st.button("2. Train Leak (20s)", width="stretch"):
            st.session_state.leak_data = []
            st.session_state.rf_model = None
            st.session_state.train_mode = "leak"
            st.session_state.train_start = time.time()

        if st.button("Reset Calibration", width="stretch"):
            reset_calibration()

        st.divider()
        st.header("Pipe Geometry & Clarity")
        st.session_state.s32_cm = st.number_input(
            "Sensor 32 right of Tap (cm)", 1.0, 2000.0, float(st.session_state.s32_cm), 0.5
        )
        st.session_state.s34_cm = st.number_input(
            "Sensor 34 right of Tap (cm)", 2.0, 2000.0, float(st.session_state.s34_cm), 0.5
        )
        st.session_state.mic_x_cm = st.number_input(
            "Mic Position from Tap (cm)", 0.0, 2000.0, float(st.session_state.mic_x_cm), 0.5
        )
        st.session_state.mic_y_cm = st.number_input(
            "Mic Radial Offset (cm)", 0.5, 200.0, float(st.session_state.mic_y_cm), 0.5
        )
        st.session_state.wave_speed_ms = st.slider(
            "PVC Wave Speed (m/s)", 200.0, 650.0, float(st.session_state.wave_speed_ms), 10.0
        )
        st.session_state.d_ref_cm = st.number_input(
            "Clarity Reference Distance (cm)", 1.0, 100.0, float(st.session_state.d_ref_cm), 1.0
        )
        st.session_state.margin = st.slider(
            "Motor Noise Margin (sigma)", 1.0, 4.0, float(st.session_state.margin), 0.25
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
    """Lazy-import scikit-learn and fit IsolationForest and optional RandomForest models."""
    from sklearn.ensemble import IsolationForest, RandomForestClassifier

    if len(st.session_state.normal_data) >= 10:
        x_norm = np.array(st.session_state.normal_data)
        iso = IsolationForest(contamination=0.03, random_state=42)
        iso.fit(x_norm)
        st.session_state.iso_model = iso
        st.session_state.auto_thresholds = {
            "mean": x_norm.mean(axis=0),
            "p95": np.percentile(x_norm, 95, axis=0),
            "std": np.maximum(x_norm.std(axis=0), 5.0),
        }

    if len(st.session_state.normal_data) >= 10 and len(st.session_state.leak_data) >= 10:
        x_norm = np.array(st.session_state.normal_data)
        x_leak = np.array(st.session_state.leak_data)
        x_all = np.vstack([x_norm, x_leak])
        y_all = np.array([0] * len(x_norm) + [1] * len(x_leak))
        rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        rf.fit(x_all, y_all)
        st.session_state.rf_model = rf


def compute_spatial(history_df: pd.DataFrame, latest_row: pd.Series, hiss_over: bool) -> dict:
    """Compare Sensor 32 and Sensor 34 via TDOA or amplitude ratio and compute clarity."""
    x32 = float(st.session_state.s32_cm)
    x34 = float(st.session_state.s34_cm)
    spacing_l = max(abs(x34 - x32), 1.0)
    wave_speed = float(st.session_state.wave_speed_ms)
    gate = float(st.session_state.corr_gate)
    mic_x = float(st.session_state.mic_x_cm)
    mic_y = float(st.session_state.mic_y_cm)
    d_ref = float(st.session_state.d_ref_cm)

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
            x_cm = TAP_POS_CM if hiss_over else float(np.clip(x_raw, TAP_POS_CM, x32))
            zone = f"Near Tap ({TAP_POS_CM:.0f} - {x32:.0f} cm)"
        elif delta_cm <= -TAP_ZONE_LOCK_RATIO * spacing_l:
            x_cm = x34
            zone = f"Near Sensor 34 ({x34:.0f} cm)"
        else:
            x_cm = float(np.clip(x_raw, TAP_POS_CM, max(x32, x34)))
            zone = "Between Sensor 32 & 34"
        method = "TDOA"
        st.session_state.last_valid_x_cm = x_cm
    else:
        tdoa_us = float(latest_row["TDOA_us"])
        corr = float(latest_row["Corr"])
        if pzt_total > 1e-6:
            ratio_34 = pzt2 / pzt_total
            x_cm = float(np.clip(x32 + ratio_34 * (x34 - x32), min(x32, x34), max(x32, x34)))
            method = "PZT Ratio"
            if pzt1 > pzt2 * 1.15:
                zone = "Closer to Sensor 32 (Amplitude)"
            elif pzt2 > pzt1 * 1.15:
                zone = "Closer to Sensor 34 (Amplitude)"
            else:
                zone = "Midpoint Between Sensors"
        else:
            x_cm = float(st.session_state.last_valid_x_cm)
            method = "Baseline"
            zone = "Monitoring"

    d32 = abs(x_cm - x32)
    d34 = abs(x_cm - x34)
    if abs(d32 - d34) < 0.25:
        closer_sensor = "Equidistant"
    elif d32 < d34:
        closer_sensor = "Sensor 32 (PZT 1)"
    else:
        closer_sensor = "Sensor 34 (PZT 2)"

    d_mic = float(np.hypot(x_cm - mic_x, mic_y))
    l_true = float(latest_row["dB"]) + 20.0 * np.log10(max(d_mic, 0.5) / max(d_ref, 0.5))

    return {
        "x32": x32,
        "x34": x34,
        "d_ref": d_ref,
        "tdoa_locked": tdoa_locked,
        "tdoa_us": tdoa_us,
        "corr": corr,
        "method": method,
        "x_cm": x_cm,
        "d32_cm": d32,
        "d34_cm": d34,
        "closer_sensor": closer_sensor,
        "pzt32_share": pzt32_share,
        "pzt34_share": pzt34_share,
        "d_mic_cm": d_mic,
        "l_true_db": l_true,
        "zone": zone,
    }


def evaluate_detection(
    latest: pd.Series, spatial: dict, hiss_over: bool, pzt_over: bool
) -> tuple[str, str, str]:
    """Run ML inference, filter off-pipe noise, apply 2-frame debouncing, and return alert."""
    x_live = latest[FEATURES].values.astype(float).reshape(1, -1)
    raw_leak = False
    reasons = []
    mode_note = ""
    body_txt = "Turn the motor ON with the tap closed, then click 1. Train Normal (20s) in the sidebar."

    if st.session_state.rf_model is not None:
        prob = float(st.session_state.rf_model.predict_proba(x_live)[0][1])
        mode_note = f"Supervised Model Confidence: {prob * 100:.0f}%"
        body_txt = f"All sensors within safe motor range | {mode_note}"
        if prob >= RF_LEAK_PROB_THRESHOLD:
            raw_leak = True
            reasons.append("Leak signature matched")

    elif st.session_state.iso_model is not None and st.session_state.auto_thresholds is not None:
        pred = int(st.session_state.iso_model.predict(x_live)[0])
        th = st.session_state.auto_thresholds
        cutoffs = th["p95"] + float(st.session_state.margin) * th["std"]
        mode_note = "Motor-Adaptive Model Active"

        if hiss_over and not pzt_over and not spatial["tdoa_locked"]:
            body_txt = f"External room noise ignored (no pipe vibration match) | {mode_note}"
        else:
            if (pred == -1 and (hiss_over or pzt_over)) or (
                latest["Hiss_Hz"] > cutoffs[5] + th["std"][5]
            ):
                raw_leak = True
                if hiss_over:
                    reasons.append("High airborne hiss")
                if pzt_over:
                    reasons.append("High pipe vibration")
            body_txt = f"All sensors within safe motor range | {mode_note}"

    st.session_state.leak_streak = st.session_state.leak_streak + 1 if raw_leak else 0

    if st.session_state.iso_model is None and st.session_state.rf_model is None:
        return "info", "Calibration Needed", body_txt

    if st.session_state.leak_streak >= DEBOUNCE_FRAMES:
        leak_body = (
            f"Cause: {' + '.join(reasons)} | Method: {spatial['method']} | "
            f"Zone: {spatial['zone']} | Tap Dist: {spatial['x_cm']:.1f} cm | "
            f"Closer: {spatial['closer_sensor']} | Mic Dist: {spatial['d_mic_cm']:.1f} cm | "
            f"Clarity: {spatial['l_true_db']:.1f} dB | {mode_note}"
        )
        return "error", "LEAK DETECTED", leak_body

    return "success", "NORMAL - No Leak Detected", body_txt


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


def render_metrics_and_comparison(latest: pd.Series, spatial: dict) -> None:
    """Render metric cards, Sensor 32 vs 34 comparison table, thresholds, and charts."""
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Sensor 32 (5 cm)", f"{latest['PZT1']:.1f}", border=True, height="stretch")
    r1c2.metric("Sensor 34 (15 cm)", f"{latest['PZT2']:.1f}", border=True, height="stretch")
    r1c3.metric("Mic Sound Level", f"{latest['dB']:.1f} dB", border=True, height="stretch")
    r1c4.metric("Hiss Band (1-4 kHz)", f"{latest['Hiss_Hz']:.1f}", border=True, height="stretch")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric(
        "Position from Tap",
        f"{spatial['x_cm']:.1f} cm",
        f"{spatial['method']}: {spatial['zone']}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    r2c2.metric(
        "Closer Sensor",
        spatial["closer_sensor"],
        f"32: {spatial['d32_cm']:.1f} cm | 34: {spatial['d34_cm']:.1f} cm",
        delta_color="off",
        border=True,
        height="stretch",
    )
    r2c3.metric(
        "Distance from Mic",
        f"{spatial['d_mic_cm']:.1f} cm",
        border=True,
        height="stretch",
    )
    r2c4.metric(
        f"Clarity Level (@ {spatial['d_ref']:.0f} cm)",
        f"{spatial['l_true_db']:.1f} dB",
        f"TDOA {spatial['tdoa_us']:+.0f} us | Corr {spatial['corr']:.2f}",
        delta_color="off",
        border=True,
        height="stretch",
    )

    st.subheader("Sensor 32 vs Sensor 34 Distance Comparison")
    comparison_df = pd.DataFrame({
        "Sensor": ["Sensor 32 (PZT 1)", "Sensor 34 (PZT 2)"],
        "Position from Tap (cm)": [round(spatial["x32"], 1), round(spatial["x34"], 1)],
        "Live Vibration": [round(float(latest["PZT1"]), 1), round(float(latest["PZT2"]), 1)],
        "Vibration Share (%)": [round(spatial["pzt32_share"], 1), round(spatial["pzt34_share"], 1)],
        "Distance to Estimate (cm)": [round(spatial["d32_cm"], 1), round(spatial["d34_cm"], 1)],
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
        alt="Comparison of Sensor 32 and Sensor 34 distances and readings",
    )

    if st.session_state.auto_thresholds is not None:
        th = st.session_state.auto_thresholds
        cutoffs = th["p95"] + float(st.session_state.margin) * th["std"]
        with st.expander("View Learned Motor Thresholds", expanded=False):
            st.dataframe(
                pd.DataFrame({
                    "Sensor Feature": FEATURES,
                    "Live Reading": np.round(latest[FEATURES].values.astype(float), 1),
                    "Normal Average": np.round(th["mean"], 1),
                    "Normal 95% Peak": np.round(th["p95"], 1),
                    "Leak Trigger Cutoff": np.round(cutoffs, 1),
                }),
                width="stretch",
                hide_index=True,
                alt="Auto-learned motor noise thresholds",
            )

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            st.subheader("Airborne Sound (INMP441 Mic)")
            st.line_chart(
                st.session_state.history[["MIC_RMS", "Mid_Hz", "Hiss_Hz"]],
                height=230,
                alt="Airborne sound levels from INMP441 microphone",
            )
    with g2:
        with st.container(border=True):
            st.subheader("Pipe Vibration (Sensor 32 & Sensor 34)")
            st.line_chart(
                st.session_state.history[["PZT1", "PZT2"]],
                height=230,
                alt="Pipe vibration levels from Sensor 32 and Sensor 34",
            )


def handle_calibration_timer() -> None:
    """Update the 20-second calibration timer and fit ML models on completion."""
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
    """Poll ESP32 serial stream every 300ms, update ML state, and render live view."""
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

        core = [pkt[:6] for pkt in packets]
        if st.session_state.train_mode == "normal":
            st.session_state.normal_data.extend(core)
        elif st.session_state.train_mode == "leak":
            st.session_state.leak_data.extend(core)

    handle_calibration_timer()

    if st.session_state.history.empty:
        st.info("Connected. Waiting for first packet from ESP32...")
        return

    latest = st.session_state.history.iloc[-1]
    hiss_over = False
    pzt_over = False
    if st.session_state.auto_thresholds is not None:
        th = st.session_state.auto_thresholds
        cutoffs = th["p95"] + float(st.session_state.margin) * th["std"]
        hiss_over = bool(latest["Hiss_Hz"] > cutoffs[5] or latest["MIC_RMS"] > cutoffs[2])
        pzt_over = bool(latest["PZT1"] > cutoffs[0] or latest["PZT2"] > cutoffs[1])

    spatial = compute_spatial(st.session_state.history, latest, hiss_over)

    if st.session_state.train_mode is None:
        level, title, body = evaluate_detection(latest, spatial, hiss_over, pzt_over)
        render_status_banner(level, title, body)

    render_metrics_and_comparison(latest, spatial)


init_session_state()
render_sidebar()

st.title("Pipeline Leak Detection Monitor")
st.caption(
    f"Tap at {TAP_POS_CM:.0f} cm | Sensor 32 at {st.session_state.s32_cm:.0f} cm right | "
    f"Sensor 34 at {st.session_state.s34_cm:.0f} cm right | "
    f"INMP441 Mic at x={st.session_state.mic_x_cm:.0f} cm, y={st.session_state.mic_y_cm:.0f} cm"
)

live_monitor()
