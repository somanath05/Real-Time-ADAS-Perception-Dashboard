
import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
import tempfile
import time
import winsound  # Windows: plays on the PC running Streamlit

# Must be the FIRST Streamlit call
st.set_page_config(
    page_title="ADAS Dashboard",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ---
def local_css():
    st.markdown(
        """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        div.stButton > button:first-child {
            background-color: #0066cc; color: white; border-radius: 6px;
            border: none; padding: 0.5rem 1rem; font-weight: 600;
            transition: all 0.3s ease;
        }
        div.stButton > button:first-child:hover {
            background-color: #0052a3; box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }
    </style>
    """,
        unsafe_allow_html=True,
    )

local_css()

# --- CONFIGURATION ---
AUTHORIZED_USERS = {
    "Somanath": "kle123",
    "Somnath": "kle123",
    "Ranjitha": "bcs078",
    "Sanjata": "bcs109",
    "Shruthi": "bcs131",
}

TARGET_CLASSES = [0, 1, 2, 3, 5, 7, 9, 11]

# Proximity / audio tuning
BEEP_INTERVAL_S = 0.5   # seconds between beeps while hazard persists
BEEP_FREQ_HZ = 1200
BEEP_DURATION_MS = 120

# --- CORE FUNCTIONS ---
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

def process_frame(frame, conf_val, model):
    h, w, _ = frame.shape
    danger_zone_y = int(h * 0.65)

    results = model.track(
        frame, conf=conf_val, classes=TARGET_CLASSES, persist=True, verbose=False
    )

    detected_info = {}
    system_state = "🟢 NORMAL CRUISING"
    collision_warning = False
    stop_sign_detected = False
    traffic_light_detected = False

    annotated_frame = frame.copy()

    if results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes.xyxy.cpu()
        clss = results[0].boxes.cls.cpu().tolist()
        confs = results[0].boxes.conf.cpu().tolist()

        track_ids = (
            results[0].boxes.id.int().cpu().tolist()
            if results[0].boxes.id is not None
            else [None] * len(boxes)
        )

        for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
            x1, y1, x2, y2 = map(int, box)
            cls_int = int(cls)
            label = model.names[cls_int]

            if cls_int == 11:
                stop_sign_detected = True
            if cls_int == 9:
                traffic_light_detected = True

            pixel_height = y2 - y1
            dist = round(700 / pixel_height, 1) if pixel_height > 0 else 0.0

            if dist < 3.0:
                color = (0, 0, 255)
            elif dist < 10.0:
                color = (0, 165, 255)
            else:
                color = (0, 255, 0)

            if cls_int == 9:
                color = (0, 255, 255)
            if cls_int == 11:
                color = (200, 0, 200)

            is_obstacle = cls_int not in [9, 11]
            in_danger_zone = y2 > danger_zone_y and dist < 3.0

            if is_obstacle and in_danger_zone:
                collision_warning = True
                cv2.rectangle(annotated_frame, (0, 0), (w, h), (0, 0, 255), 6)
                cv2.putText(
                    annotated_frame,
                    "!!! HAZARD AVOIDANCE !!!",
                    (w // 6, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    3,
                )

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            id_text = f" #{track_id}" if track_id is not None else ""
            display_text = f"{label.upper()}{id_text} | {dist}m"

            (text_w, text_h), _ = cv2.getTextSize(
                display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                annotated_frame, (x1, y1 - 20), (x1 + text_w, y1), color, -1
            )
            cv2.putText(
                annotated_frame,
                display_text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0)
                if color in [(0, 255, 0), (0, 255, 255)]
                else (255, 255, 255),
                1,
            )

            detected_info[f"{label.capitalize()}{id_text}"] = dist

    if collision_warning:
        system_state = "🛑 EMERGENCY BRAKING"
    elif stop_sign_detected:
        system_state = "🔴 DECELERATING: STOP SIGN"
    elif traffic_light_detected:
        system_state = "🟡 INTERSECTION: SCANNING LIGHTS"

    return annotated_frame, detected_info, system_state, collision_warning

# --- UI COMPONENTS ---
def render_login():
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.2, 1])

    with col2:
        st.markdown(
            "<h2 style='text-align: center;'>ADAS Central Portal</h2>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align: center; color: gray;'>Autonomous Vehicle Sensory Network</p>",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            username = st.text_input("Operator ID", placeholder="Enter your ID")
            password = st.text_input(
                "Security Key", type="password", placeholder="Enter password"
            )

            if st.button("Authenticate", use_container_width=True):
                if username in AUTHORIZED_USERS and AUTHORIZED_USERS[username] == password:
                    st.session_state["logged_in"] = True
                    st.session_state["user_name"] = username
                    st.rerun()
                else:
                    st.error("⚠️ Invalid Operator ID or Security Key.")

def render_dashboard():
    col1, col2 = st.columns([4, 1])
    with col1:
        st.title("Dynamic Environment Scanner")
    with col2:
        st.markdown(
            f"<div style='text-align: right; padding-top: 20px;'>👤 <b>{st.session_state['user_name']}</b><br><span style='color:green'>🟢 Sensors Online</span></div>",
            unsafe_allow_html=True,
        )
        if st.button("Logout", key="logout_btn", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["user_name"] = ""
            st.rerun()

    st.markdown("---")

    with st.sidebar:
        st.header("⚙️ ADAS Configuration")
        with st.expander("🎥 Input Source", expanded=True):
            uploaded_file = st.file_uploader("Upload media", type=["mp4", "mov", "avi"])

        with st.expander(" Perception Parameters", expanded=True):
            conf_threshold = st.slider(
                "AI Confidence Threshold", 0.1, 1.0, 0.45, 0.05
            )

        with st.expander(" Performance Tuning", expanded=True):
            st.markdown(
                "<small>Lower resolution increases FPS significantly.</small>",
                unsafe_allow_html=True,
            )
            speed_mode = st.radio(
                "Processing Resolution",
                ("Fast (480p)", "Balanced (720p)", "Original"),
                index=0,
            )

        start_btn = st.button("▶️ Launch Perception Stream", use_container_width=True)
        stop_btn = st.button("⏹️ Halt Stream", use_container_width=True)

    stream_col, stats_col = st.columns([3, 1])

    with stream_col:
        st.subheader("Live Forward Camera")
        video_placeholder = st.empty()
        video_placeholder.info(
            "Waiting for telemetry... Configure settings and Launch Stream."
        )

    with stats_col:
        st.subheader("System Telemetry")
        status_placeholder = st.empty()
        fps_placeholder = st.empty()
        st.markdown("---")
        stats_container = st.empty()

    if start_btn:
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            tfile.flush()
            source = tfile.name
        else:
            st.sidebar.error("⚠️ Please upload a video file first.")
            st.stop()

        try:
            model = load_model()
            cap = cv2.VideoCapture(source)

            if not cap.isOpened():
                st.error("Error: Could not access optical sensors (Video).")
                st.stop()

            prev_time = time.time()
            last_beep_time = 0.0

            while cap.isOpened() and not stop_btn:
                ret, frame = cap.read()
                if not ret:
                    video_placeholder.warning("End of perception stream.")
                    break

                orig_h, orig_w = frame.shape[:2]
                if speed_mode == "Fast (480p)":
                    target_w = int(orig_w * (480 / orig_h))
                    frame = cv2.resize(frame, (target_w, 480))
                elif speed_mode == "Balanced (720p)":
                    target_w = int(orig_w * (720 / orig_h))
                    frame = cv2.resize(frame, (target_w, 720))

                annotated_frame, detected_info, system_state, collision_warning = (
                    process_frame(frame, conf_threshold, model)
                )

                # Audible hazard alert (throttled). Sound plays on the machine running the Streamlit server.
                if collision_warning:
                    now = time.time()
                    if now - last_beep_time >= BEEP_INTERVAL_S:
                        try:
                            winsound.Beep(BEEP_FREQ_HZ, BEEP_DURATION_MS)
                        except RuntimeError:
                            pass
                        last_beep_time = now

                current_time = time.time()
                fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0.0
                prev_time = current_time

                cv2.putText(
                    annotated_frame,
                    f"FPS: {int(fps)}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(
                    rgb_frame, channels="RGB", use_container_width=True
                )

                status_color = "green"
                if "EMERGENCY" in system_state or "DECELERATING" in system_state:
                    status_color = "red"
                elif "INTERSECTION" in system_state:
                    status_color = "orange"

                status_placeholder.markdown(
                    f"<h3 style='color: {status_color}; text-align: center;'>{system_state}</h3>",
                    unsafe_allow_html=True,
                )
                fps_placeholder.markdown(
                    f"<p style='text-align: center; color: gray;'>Processing Speed: {int(fps)} FPS</p>",
                    unsafe_allow_html=True,
                )

                with stats_container.container():
                    st.markdown("#### Tracked Targets")
                    if not detected_info:
                        st.info("Path is clear.")
                    else:
                        for label, dist in detected_info.items():
                            st.metric(label=str(label), value=f"{dist} m")

            cap.release()

        except Exception as e:
            st.error(f"System Failure: {e}")

# --- MAIN APP ROUTING ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "user_name" not in st.session_state:
    st.session_state["user_name"] = ""

if not st.session_state["logged_in"]:
    render_login()
else:
    render_dashboard()
