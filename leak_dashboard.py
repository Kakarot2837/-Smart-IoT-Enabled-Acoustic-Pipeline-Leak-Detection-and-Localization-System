import re
import time
import serial
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Pipeline Leak Detection Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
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


def inject_light_theme_css() -> None:
    """Apply clean white theme CSS, hide left sidebar, and prevent top-bar clipping."""
    st.markdown(
        """
        <style>
          [data-testid="stSidebar"],
          [data-testid="collapsedControl"],
          #MainMenu,
          footer {
            display: none !important;
          }

          .stApp {
            background-color: #f8fafc !important;
            color: #0f172a !important;
            font-family: "Inter", "Segoe UI", system-ui, sans-serif;
          }

          header[data-testid="stHeader"] {
            background-color: #f8fafc !important;
          }

          .block-container,
          .stMainBlockContainer {
            padding-top: 3.5rem !important;
            padding-bottom: 2rem !important;
            max-width: 1360px !important;
          }

          h1, h2, h3, h4, p, label, .stMarkdown, .stCaption {
            color: #0f172a !important;
          }

          div[data-baseweb="input"] > div,
          div[data-baseweb="base-input"] > input {
            background-color: #ffffff !important;
            color: #0f172a !important;
          }
          div[data-baseweb="input"] {
            border: 1px solid #cbd5e1 !important;
            border-radius: 8px !important;
            background-color: #ffffff !important;
          }

          .stButton > button {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
          }
          .stButton > button[kind="primary"],
          .stButton > button[data-testid="stBaseButton-primary"] {
            background-color: #2563eb !important;
            color: #ffffff !important;
            border-color: #2563eb !important;
          }
          .stButton > button[kind="primary"] p,
          .stButton > button[data-testid="stBaseButton-primary"] p {
            color: #ffffff !important;
          }
          .stButton > button:hover {
            border-color: #2563eb !important;
          }

          div[data-testid="stMetric"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 10px !important;
            padding: 14px 16px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }
          div[data-testid="stMetricLabel"] p {
            color: #475569 !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
          }
          div[data-testid="stMetricValue"] {
            color: #0f172a !important;
            font-size: 24px !important;
            font-weight: 700 !important;
          }
          div[data-testid="stMetricDelta"] {
            color: #64748b !important;
          }

          div[data-testid="stExpander"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 10px !important;
          }
          div[data-testid="stExpander"] summary p {
            color: #0f172a !important;
            font-weight: 600 !important;
          }

          .status-box {
            border-radius: 10px;
            padding: 16px 20px;
            margin: 12px 0 14px 0;
            border-left: 6px solid #2563eb;
            background-color: #eff6ff;
            color: #1e3a8a;
          }
          .status-safe {
            border-left-color: #16a34a;
            background-color: #f0fdf4;
            color: #14532d;
          }
          .status-leak {
            border-left-color: #dc2626;
            background-color: #fef2f2;
            color: #7f1d1d;
          }
          .status-warn {
            border-left-color: #d97706;
            background-color: #fffbeb;
            color: #78350f;
          }
          .status-title {
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 3px;
          }
          .status-sub {
            font-size: 13.5px;
            opacity: 0.92;
          }

          .card-box {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize persistent dashboard session state once."""
    defaults = {
        "ser": None,
        "com_port": DEFAULT_COM_PORT,
        "baud_rate": DEFAULT_BAUD_RATE,
        "conn_status": "",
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


def render_header_and_controls() -> None:
    """Render page title, single-row connection/training bar, and settings expander."""
    is_connected = st.session_state.ser is not None and st.session_state.ser.is_open
    conn_label = f"Connected ({st.session_state.com_port})" if is_connected else "Disconnected"
    conn_color = "#16a34a" if is_connected else "#64748b"

    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
          <div>
            <div style="font-size:26px; font-weight:800; color:#0f172a; line-height:1.15;">
              Pipeline Leak Detection Monitor
            </div>
            <div style="font-size:13.5px; color:#475569; margin-top:3px;">
              Layout: Tap at {TAP_POS_CM:.0f} cm &nbsp;|&nbsp;
              Sensor 32 at {st.session_state.s32_cm:.0f} cm right &nbsp;|&nbsp;
              Sensor 34 at {st.session_state.s34_cm:.0f} cm right
            </div>
          </div>
          <div style="padding:6px 14px; border-radius:999px; background:#ffffff; border:1px solid #cbd5e1; font-size:13px; font-weight:600; color:{conn_color};">
            Status: {conn_label}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns(
            [1.2, 1.2, 1.3, 1.6, 1.6, 1.0], vertical_alignment="bottom"
        )
        with c1:
            st.session_state.com_port = st.text_input("COM Port", value=st.session_state.com_port)
        with c2:
            st.session_state.baud_rate = st.number_input(
                "Baud Rate", value=int(st.session_state.baud_rate), step=9600
            )
        with c3:
            if not is_connected:
                if st.button("Connect", type="primary", width="stretch"):
                    try:
                        st.session_state.ser = serial.Serial(
                            st.session_state.com_port,
                            int(st.session_state.baud_rate),
                            timeout=0.05,
                        )
                        st.session_state.ser.reset_input_buffer()
                        st.session_state.conn_status = ""
                        st.rerun()
                    except Exception as exc:
                        st.session_state.conn_status = (
                            f"Could not open {st.session_state.com_port}: {exc}"
                        )
            else:
                if st.button("Disconnect", width="stretch"):
                    try:
                        st.session_state.ser.close()
                    except Exception:
                        pass
                    st.session_state.ser = None
                    st.rerun()
        with c4:
            if st.button("1. Train Normal (20s)", width="stretch"):
                reset_calibration()
                st.session_state.train_mode = "normal"
                st.session_state.train_start = time.time()
        with c5:
            if st.button("2. Train Leak (20s)", width="stretch"):
                st.session_state.leak_data = []
                st.session_state.rf_model = None
                st.session_state.train_mode = "leak"
                st.session_state.train_start = time.time()
        with c6:
            if st.button("Reset", width="stretch"):
                reset_calibration()

    if st.session_state.conn_status:
        st.error(st.session_state.conn_status)

    with st.expander("Pipe Geometry & Calibration Settings", expanded=False):
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.session_state.s32_cm = st.number_input(
                "Sensor 32 right of Tap (cm)", 1.0, 2000.0, float(st.session_state.s32_cm), 0.5
            )
            st.session_state.s34_cm = st.number_input(
                "Sensor 34 right of Tap (cm)", 2.0, 2000.0, float(st.session_state.s34_cm), 0.5
            )
        with s2:
            st.session_state.mic_x_cm = st.number_input(
                "Mic position from Tap (cm)", 0.0, 2000.0, float(st.session_state.mic_x_cm), 0.5
            )
            st.session_state.mic_y_cm = st.number_input(
                "Mic distance from Pipe (cm)", 0.5, 200.0, float(st.session_state.mic_y_cm), 0.5
            )
        with s3:
            st.session_state.wave_speed_ms = st.slider(
                "PVC Wave Speed (m/s)", 200.0, 650.0, float(st.session_state.wave_speed_ms), 10.0
            )
            st.session_state.d_ref_cm = st.number_input(
                "Clarity Reference Dist (cm)", 1.0, 100.0, float(st.session_state.d_ref_cm), 1.0
            )
        with s4:
            st.session_state.margin = st.slider(
                "Motor Noise Margin (sigma)", 1.0, 4.0, float(st.session_state.margin), 0.25
            )
            st.session_state.corr_gate = st.slider(
                "Min TDOA Correlation", 0.05, 0.80, float(st.session_state.corr_gate), 0.05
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
    """Estimate leak coordinate x_cm from TDOA, sensor distances, and normalized dB clarity."""
    x32 = float(st.session_state.s32_cm)
    x34 = float(st.session_state.s34_cm)
    spacing_l = max(abs(x34 - x32), 1.0)
    wave_speed = float(st.session_state.wave_speed_ms)
    gate = float(st.session_state.corr_gate)
    mic_x = float(st.session_state.mic_x_cm)
    mic_y = float(st.session_state.mic_y_cm)
    d_ref = float(st.session_state.d_ref_cm)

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
        st.session_state.last_valid_x_cm = x_cm
    else:
        tdoa_us = float(latest_row["TDOA_us"])
        corr = float(latest_row["Corr"])
        x_cm = float(st.session_state.last_valid_x_cm)
        zone = "Monitoring"

    d32 = abs(x_cm - x32)
    d34 = abs(x_cm - x34)
    d_mic = float(np.hypot(x_cm - mic_x, mic_y))
    l_true = float(latest_row["dB"]) + 20.0 * np.log10(max(d_mic, 0.5) / max(d_ref, 0.5))

    return {
        "x32": x32,
        "x34": x34,
        "mic_x": mic_x,
        "mic_y": mic_y,
        "d_ref": d_ref,
        "tdoa_locked": tdoa_locked,
        "tdoa_us": tdoa_us,
        "corr": corr,
        "x_cm": x_cm,
        "d32_cm": d32,
        "d34_cm": d34,
        "d_mic_cm": d_mic,
        "l_true_db": l_true,
        "zone": zone,
    }


def evaluate_detection(latest: pd.Series, spatial: dict, hiss_over: bool, pzt_over: bool) -> tuple[bool, str, str, str]:
    """Run ML inference, filter off-pipe noise, apply 2-frame debouncing, and format status."""
    x_live = latest[FEATURES].values.astype(float).reshape(1, -1)
    raw_leak = False
    reasons = []
    mode_note = ""
    sub_txt = "Turn the motor ON with the tap closed, then click 1. Train Normal (20s) above."

    if st.session_state.rf_model is not None:
        prob = float(st.session_state.rf_model.predict_proba(x_live)[0][1])
        mode_note = f"Supervised Model Confidence: {prob * 100:.0f}%"
        sub_txt = f"All sensors within safe motor range | {mode_note}"
        if prob >= RF_LEAK_PROB_THRESHOLD:
            raw_leak = True
            reasons.append("Leak signature matched")

    elif st.session_state.iso_model is not None and st.session_state.auto_thresholds is not None:
        pred = int(st.session_state.iso_model.predict(x_live)[0])
        th = st.session_state.auto_thresholds
        cutoffs = th["p95"] + float(st.session_state.margin) * th["std"]
        mode_note = "Motor-Adaptive Model Active"

        if hiss_over and not pzt_over and not spatial["tdoa_locked"]:
            sub_txt = f"External room noise ignored (no pipe vibration match) | {mode_note}"
        else:
            if (pred == -1 and (hiss_over or pzt_over)) or (
                latest["Hiss_Hz"] > cutoffs[5] + th["std"][5]
            ):
                raw_leak = True
                if hiss_over:
                    reasons.append("High airborne hiss")
                if pzt_over:
                    reasons.append("High pipe vibration")
            sub_txt = f"All sensors within safe motor range | {mode_note}"

    st.session_state.leak_streak = st.session_state.leak_streak + 1 if raw_leak else 0

    if st.session_state.iso_model is None and st.session_state.rf_model is None:
        return False, "status-box", "Calibration Needed", sub_txt

    if st.session_state.leak_streak >= DEBOUNCE_FRAMES:
        leak_summary = (
            f"Cause: {' + '.join(reasons)} | Zone: {spatial['zone']} | "
            f"Distance from Tap: {spatial['x_cm']:.1f} cm | "
            f"Distance from Mic: {spatial['d_mic_cm']:.1f} cm | "
            f"Clarity Level: {spatial['l_true_db']:.1f} dB | {mode_note}"
        )
        return True, "status-box status-leak", "LEAK DETECTED", leak_summary

    return False, "status-box status-safe", "NORMAL - No Leak Detected", sub_txt


def render_pipe_map(spatial: dict, is_leak: bool) -> None:
    """Render light-mode SVG pipe diagram from Tap (0 cm) through Sensor 32 and Sensor 34."""
    pipe_max = max(spatial["x34"] + 5.0, spatial["mic_x"] + 5.0, 20.0)

    def to_px(cm_val: float) -> float:
        return 80.0 + (float(cm_val) / pipe_max) * 740.0

    tap_x = to_px(TAP_POS_CM)
    s32_x = to_px(spatial["x32"])
    s34_x = to_px(spatial["x34"])
    mic_x = to_px(spatial["mic_x"])
    leak_x = to_px(spatial["x_cm"])

    pin_color = "#dc2626" if is_leak else ("#d97706" if spatial["tdoa_locked"] else "#94a3b8")
    pin_text = (
        f"LEAK: {spatial['x_cm']:.1f} cm from Tap"
        if is_leak
        else f"Signal: {spatial['x_cm']:.1f} cm"
    )
    box_x = max(85.0, min(745.0, leak_x - 75.0))

    st.markdown(
        f"""
        <div class="card-box">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
            <div style="font-size:15px; font-weight:700; color:#0f172a;">Pipe Layout & Leak Position</div>
            <div style="font-size:13px; color:#475569;">
              <b>Zone:</b> {spatial['zone']} &nbsp;|&nbsp;
              <b>From Sensor 32:</b> {spatial['d32_cm']:.1f} cm &nbsp;|&nbsp;
              <b>From Sensor 34:</b> {spatial['d34_cm']:.1f} cm &nbsp;|&nbsp;
              <b>From Mic:</b> {spatial['d_mic_cm']:.1f} cm
            </div>
          </div>
          <svg viewBox="0 0 900 185" width="100%" style="display:block;">
            <rect x="65" y="72" width="770" height="28" rx="14" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/>

            <line x1="{tap_x:.1f}" y1="102" x2="{tap_x:.1f}" y2="112" stroke="#64748b" stroke-width="1.5"/>
            <line x1="{s32_x:.1f}" y1="102" x2="{s32_x:.1f}" y2="112" stroke="#64748b" stroke-width="1.5"/>
            <line x1="{s34_x:.1f}" y1="102" x2="{s34_x:.1f}" y2="112" stroke="#64748b" stroke-width="1.5"/>

            <rect x="{tap_x - 10:.1f}" y="62" width="20" height="48" rx="4" fill="#2563eb"/>
            <text x="{tap_x:.1f}" y="42" fill="#1d4ed8" font-size="13" font-weight="700" text-anchor="middle">Tap / Valve</text>
            <text x="{tap_x:.1f}" y="56" fill="#475569" font-size="11.5" text-anchor="middle">0 cm</text>

            <rect x="{s32_x - 9:.1f}" y="63" width="18" height="10" rx="3" fill="#0284c7"/>
            <line x1="{s32_x:.1f}" y1="52" x2="{s32_x:.1f}" y2="63" stroke="#0284c7" stroke-width="1.5"/>
            <text x="{s32_x:.1f}" y="34" fill="#0369a1" font-size="13" font-weight="700" text-anchor="middle">Sensor 32</text>
            <text x="{s32_x:.1f}" y="48" fill="#475569" font-size="11.5" text-anchor="middle">{spatial['x32']:.0f} cm right</text>

            <rect x="{s34_x - 9:.1f}" y="63" width="18" height="10" rx="3" fill="#7c3aed"/>
            <line x1="{s34_x:.1f}" y1="52" x2="{s34_x:.1f}" y2="63" stroke="#7c3aed" stroke-width="1.5"/>
            <text x="{s34_x:.1f}" y="34" fill="#6d28d9" font-size="13" font-weight="700" text-anchor="middle">Sensor 34</text>
            <text x="{s34_x:.1f}" y="48" fill="#475569" font-size="11.5" text-anchor="middle">{spatial['x34']:.0f} cm right</text>

            <circle cx="{mic_x:.1f}" cy="162" r="7" fill="#16a34a"/>
            <text x="{mic_x + 14:.1f}" y="166" fill="#15803d" font-size="12" font-weight="700">Mic INMP441 ({spatial['mic_x']:.0f} cm)</text>

            <circle cx="{leak_x:.1f}" cy="86" r="15" fill="{pin_color}" fill-opacity="0.20"/>
            <circle cx="{leak_x:.1f}" cy="86" r="7" fill="{pin_color}" stroke="#ffffff" stroke-width="2"/>
            <rect x="{box_x:.1f}" y="116" width="150" height="24" rx="6" fill="#ffffff" stroke="{pin_color}" stroke-width="1.5"/>
            <text x="{box_x + 75.0:.1f}" y="132" fill="#0f172a" font-size="11.5" font-weight="700" text-anchor="middle">{pin_text}</text>
          </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_and_charts(latest: pd.Series, spatial: dict) -> None:
    """Render two 4-card metric rows, optional threshold table, and native line charts."""
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Sensor 32 (5 cm)", f"{latest['PZT1']:.1f}")
    r1c2.metric("Sensor 34 (15 cm)", f"{latest['PZT2']:.1f}")
    r1c3.metric("Mic Sound Level", f"{latest['dB']:.1f} dB")
    r1c4.metric("Hiss Band (1-4 kHz)", f"{latest['Hiss_Hz']:.1f}")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric(
        "Position from Tap",
        f"{spatial['x_cm']:.1f} cm",
        spatial["zone"],
        delta_color="off",
        height="stretch",
    )
    r2c2.metric(
        "Dist from 32 / 34",
        f"{spatial['d32_cm']:.1f} / {spatial['d34_cm']:.1f} cm",
        height="stretch",
    )
    r2c3.metric(
        "Dist from Mic",
        f"{spatial['d_mic_cm']:.1f} cm",
        height="stretch",
    )
    lock_note = (
        f"Signal Locked (Corr {spatial['corr']:.2f})"
        if spatial["tdoa_locked"]
        else f"Low Signal (Corr {spatial['corr']:.2f})"
    )
    r2c4.metric(
        f"Clarity Level (@ {spatial['d_ref']:.0f} cm)",
        f"{spatial['l_true_db']:.1f} dB",
        lock_note,
        delta_color="off",
        height="stretch",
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
            st.markdown("**Airborne Sound (INMP441 Mic)**")
            st.line_chart(
                st.session_state.history[["MIC_RMS", "Mid_Hz", "Hiss_Hz"]],
                height=230,
                alt="Airborne sound levels from INMP441 microphone",
            )
    with g2:
        with st.container(border=True):
            st.markdown("**Pipe Vibration (Sensor 32 & Sensor 34)**")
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
        label = "Training Normal Baseline (Motor ON, Tap Closed)"
        count = len(st.session_state.normal_data)
    else:
        label = "Training Leak Signature (Motor ON, Tap Open)"
        count = len(st.session_state.leak_data)

    st.markdown(
        f"""
        <div class="status-box status-warn">
          <div class="status-title">{label} - {remaining:.1f}s remaining</div>
          <div class="status-sub">{count} sensor readings collected</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(elapsed / TRAIN_SECONDS, 1.0))


@st.fragment(run_every="300ms")
def live_monitor() -> None:
    """Poll ESP32 serial stream every 300ms, update ML state, and render live view."""
    ser = st.session_state.ser
    if ser is None or not ser.is_open:
        st.markdown(
            """
            <div class="status-box">
              <div class="status-title">Ready to Connect</div>
              <div class="status-sub">
                Check the COM Port above and click <b>Connect</b> to begin live monitoring.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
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

    is_leak = False
    if st.session_state.train_mode is None:
        is_leak, box_class, title_txt, sub_txt = evaluate_detection(
            latest, spatial, hiss_over, pzt_over
        )
        st.markdown(
            f"""
            <div class="{box_class}">
              <div class="status-title">{title_txt}</div>
              <div class="status-sub">{sub_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_pipe_map(spatial, is_leak)
    render_metrics_and_charts(latest, spatial)


inject_light_theme_css()
init_session_state()
render_header_and_controls()
live_monitor()
