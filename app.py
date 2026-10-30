from __future__ import annotations

import cv2
import tempfile
import io
import json
import os
import smtplib
import ssl
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import threading

import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "best.pt"
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
SUPPORTED_VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]

st.set_page_config(
    page_title="Impact | Crash Detection",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("scan_history", [])
st.session_state.setdefault("selected_history_id", None)
st.session_state.setdefault("model_checkpoint", str(DEFAULT_MODEL))
st.session_state.setdefault("inference_confidence", 0.25)
st.session_state.setdefault("inference_image_size", 640)
st.session_state.setdefault("light_mode", False)

st.markdown(
    """
    <style>
    :root { --ink:#e8eef2; --muted:#8b9aa6; --panel:#111a23; --line:#243442; --accent:#45d7e8; --lime:#b9f36a; --rust:#ff806e; }
    .stApp { background:radial-gradient(ellipse at 76% -8%,#183443 0%,#0d151d 43%,#090e14 100%); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(9,14,20,.88); }
    [data-testid="stSidebar"] { background:#0d151d; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div { padding-top:1.6rem; }
    [data-testid="stSidebar"] h2 { color:var(--ink) !important; font-family:ui-sans-serif,system-ui,sans-serif; letter-spacing:-.03em; }
    [data-baseweb="input"] > div { background:#111a23; border-color:#2b4050; }
    [data-baseweb="input"] input { color:var(--ink); }
    [data-testid="stFileUploader"] button, [data-testid="stBaseButton-primary"] { background:linear-gradient(135deg,#147c91,#164d70); color:#f4fbff; border:1px solid #43d6e6; box-shadow:0 0 0 1px rgba(69,215,232,.12),0 8px 22px rgba(10,140,166,.2); }
    [data-testid="stFileUploader"] button { min-height:42px; padding:0 18px; border-radius:9px; font-weight:750; letter-spacing:.025em; transition:all .18s ease; }
    [data-testid="stFileUploader"] button:hover, [data-testid="stBaseButton-primary"]:hover { background:linear-gradient(135deg,#18a0b4,#176c91); color:#fff; border-color:#84f4fa; box-shadow:0 0 0 3px rgba(69,215,232,.12),0 10px 28px rgba(10,180,205,.28); transform:translateY(-1px); }
    [data-testid="stFileUploader"] button p { color:#f4fbff; font-weight:750; }
    [data-testid="stFileUploaderDropzone"] { display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; gap:8px; }
    [data-testid="stFileUploaderDropzone"] > span { margin-inline:auto; }
    [data-testid="stFileUploaderDropzoneInstructions"] { justify-content:center; text-align:center; width:100%; }
    [data-testid="stFileUploaderDropzoneInstructions"] > div { justify-content:center; text-align:center; width:100%; }
    .block-container { max-width:1400px; padding-top:2rem; padding-bottom:3rem; }
    html, body, [class*="css"] { font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif; }
    h1,h2,h3,p { color:var(--ink); }
    h2 { font-family:ui-sans-serif,system-ui,sans-serif; font-weight:700; letter-spacing:-.035em; }
    .eyebrow,.section-label,.metric-label { color:var(--accent); font:700 10px ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.14em; text-transform:uppercase; }
    .hero-title { font-size:clamp(2.8rem,5.5vw,4.7rem); line-height:.98; letter-spacing:-.065em; font-weight:800; margin:.7rem 0 .8rem; color:#f1f6fa; }
    .hero-title span { color:var(--accent); }
    .hero-copy { color:#a4b4c0; font-size:1rem; max-width:560px; line-height:1.65; }
    .pill { display:inline-flex; align-items:center; gap:8px; background:#102630; border:1px solid #245263; color:#a9edf3; border-radius:7px; padding:8px 12px; font:700 10px ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.07em; }
    .dot { height:7px; width:7px; border-radius:50%; background:var(--lime); box-shadow:0 0 10px #b9f36a99; }
    .section-label { color:#8da2b1; margin:0 0 .7rem; }
    .surface { background:linear-gradient(145deg,#121f29,#101821); border:1px solid var(--line); border-radius:14px; padding:22px; box-shadow:0 10px 34px rgba(0,0,0,.2); }
    .metric-card { background:linear-gradient(145deg,#13212b,#101820); border:1px solid var(--line); border-radius:12px; padding:17px 18px; min-height:104px; box-shadow:0 8px 26px rgba(0,0,0,.16); }
    .metric-value { color:#edf5f8; font-size:1.8rem; line-height:1.15; font-weight:700; margin-top:10px; letter-spacing:-.04em; }
    .metric-value.lime { color:var(--lime); }
    .metric-value.alert { color:var(--rust); }
    .small-note { color:#92a3af; font-size:.84rem; line-height:1.55; }
    .stButton > button { border-radius:8px; background:#0c8295; color:#f4fbff; font-weight:700; min-height:46px; transition:background .15s,transform .15s; }
    .stButton > button:hover { background:#0fa3b7; color:#fff; transform:translateY(-1px); }
    .stButton > button:focus { box-shadow:0 0 0 2px #090e14,0 0 0 4px var(--accent); }
    [data-testid="stFileUploader"] section { background:radial-gradient(ellipse at 50% 0%,rgba(28,104,126,.16),transparent 70%),linear-gradient(145deg,#111d27,#0d151d); border:1px dashed #3a6272; border-radius:15px; transition:border-color .18s ease,box-shadow .18s ease,background .18s ease; }
    [data-testid="stFileUploader"] section:hover { border-color:var(--accent); box-shadow:inset 0 0 26px rgba(69,215,232,.06),0 0 22px rgba(69,215,232,.08); background:radial-gradient(ellipse at 50% 0%,rgba(28,150,170,.2),transparent 72%),linear-gradient(145deg,#12232d,#0d151d); }
    [data-testid="stImage"] img { border-radius:10px; }
    [data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:11px; padding:12px 14px; }
    [data-testid="stMetricLabel"] p { color:var(--muted); }
    [data-testid="stMetricValue"] { color:var(--ink); }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background-color:var(--accent); }
    [data-testid="stSegmentedControl"] { background:#0d161e; border:1px solid var(--line); border-radius:10px; padding:5px; }
    .footer { border-top:1px solid var(--line); margin-top:3rem; padding-top:1rem; color:#718391; font:500 11px ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.035em; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_model(model_path: str):
    """Load a YOLO checkpoint once and reuse it across Streamlit reruns."""
    from ultralytics import YOLO

    return YOLO(model_path)


@st.cache_resource(show_spinner=False)
def cached_model(model_path: str, modified_at: float):
    # modified_at invalidates the cache if the checkpoint is replaced in place.
    del modified_at
    return get_model(model_path)

class LiveWebcamProcessor(VideoProcessorBase):
    def __init__(self, detector, confidence, image_size):
        self.detector = detector
        self.confidence = confidence
        self.image_size = image_size
        self.lock = threading.Lock()

        self.consecutive_accident_frames = 0
        self.last_alert_time = 0.0
        self.alert_cooldown_seconds = 60

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")

        with self.lock:
            prediction = self.detector.predict(
                source=image,
                conf=self.confidence,
                imgsz=self.image_size,
                verbose=False
            )[0]

            accident_scores = []

            for box in prediction.boxes:
                class_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                names = self.detector.names

                class_name = (
                    names.get(class_id, str(class_id))
                    if isinstance(names, dict)
                    else names[class_id]
                )

                if str(class_name).upper() == "ACCIDENT":
                    accident_scores.append(score)

            if accident_scores:
                self.consecutive_accident_frames += 1
            else:
                self.consecutive_accident_frames = 0

            annotated = prediction.plot()

            now = time.time()
            ready_to_alert = (
                self.consecutive_accident_frames >= 3
                and now - self.last_alert_time
                >= self.alert_cooldown_seconds
            )

            if ready_to_alert:
                encoded_ok, encoded_image = cv2.imencode(
                    ".png", annotated
                )

                if encoded_ok:
                    message = alert_message(
                        "live_webcam",
                        len(accident_scores),
                        max(accident_scores)
                    )

                    # Apply cooldown before sending to avoid rapid retries.
                    self.last_alert_time = now

                    try:
                        dispatch_accident_alerts(
                            message,
                            encoded_image.tobytes()
                        )
                    except Exception:
                        # Keep the video stream running if alert delivery fails.
                        pass

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )


def render_metric(label: str, value: str, tone: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value {tone}">{value}</div></div>',
        unsafe_allow_html=True,
    )


def add_history_entry(entry: dict) -> None:
    """Add a result to this user's session history, newest first."""
    entry["id"] = uuid4().hex
    entry["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state["scan_history"].insert(0, entry)
    del st.session_state["scan_history"][25:]
    st.session_state["selected_history_id"] = entry["id"]


def setting(name: str, default: str = "") -> str:
    """Read an alert setting from Streamlit secrets, then environment variables."""
    try:
        secret_value = st.secrets.get(name, "")
    except Exception:
        secret_value = ""
    return str(secret_value or os.getenv(name, default)).strip()


def telegram_is_configured() -> bool:
    return bool(setting("TELEGRAM_BOT_TOKEN") and setting("TELEGRAM_CHAT_ID"))


def email_is_configured() -> bool:
    return all(
        setting(key)
        for key in ("SMTP_HOST", "SMTP_USERNAME", "SMTP_PASSWORD", "ALERT_FROM_EMAIL", "ALERT_TO_EMAIL")
    )


def alert_message(filename: str, accident_count: int, confidence_max: float) -> str:
    detected_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return (
        "CRASH DETECTION ALERT\n"
        f"Potential accident detections: {accident_count}\n"
        f"Highest confidence: {confidence_max:.1%}\n"
        f"Image: {filename}\n"
        f"Detected: {detected_at}\n\n"
        "Automated model output. Verify the scene; do not treat this message as confirmed emergency dispatch."
    )

def send_telegram_alert(message: str, image_bytes: bytes) -> None:
    token = setting("TELEGRAM_BOT_TOKEN")
    chat_id = setting("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        raise RuntimeError("Telegram bot token or chat ID is missing.")

    boundary = "----ImpactCrashAlertBoundary"
    fields = [
        ("chat_id", chat_id.encode()),
        ("caption", message.encode()),
    ]

    body = bytearray()

    for name, value in fields:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        body.extend(value + b"\r\n")

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        b'Content-Disposition: form-data; name="photo"; '
        b'filename="crash-detection.png"\r\n'
    )
    body.extend(b"Content-Type: image/png\r\n\r\n")
    body.extend(image_bytes + b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())

    url = f"https://api.telegram.org/bot{token}/sendPhoto"

    # Three attempts maximum, including the initial attempt.
    for attempt in range(3):
        request = urllib.request.Request(
            url,
            data=bytes(body),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}"
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                result = json.loads(response.read().decode("utf-8"))

            if not result.get("ok"):
                description = result.get(
                    "description", "Telegram rejected the alert."
                )
                error_code = result.get("error_code", "unknown")
                raise RuntimeError(
                    f"Telegram API error {error_code}: {description}"
                )

            return  # Telegram confirmed successful delivery.

        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            retryable = exc.code == 429 or 500 <= exc.code <= 599

            if not retryable or attempt == 2:
                raise RuntimeError(
                    f"Telegram HTTP {exc.code}: {details[:500]}"
                ) from None

        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == 2:
                reason = getattr(exc, "reason", exc)
                raise RuntimeError(
                    f"Telegram connection failed after 3 attempts: {reason}"
                ) from None

        # Wait 1 second, then 2 seconds before subsequent attempts.
        time.sleep(2 ** attempt)

def send_email_alert(subject: str, message: str, image_bytes: bytes) -> None:
    email = EmailMessage()
    email["Subject"] = subject
    email["From"] = setting("ALERT_FROM_EMAIL")
    email["To"] = setting("ALERT_TO_EMAIL")
    email.set_content(message)
    email.add_attachment(image_bytes, maintype="image", subtype="png", filename="crash-detection.png")

    host = setting("SMTP_HOST")
    port = int(setting("SMTP_PORT", "587"))
    username = setting("SMTP_USERNAME")
    password = setting("SMTP_PASSWORD")
    use_ssl = setting("SMTP_USE_SSL", "false").lower() in {"1", "true", "yes"}
    use_tls = setting("SMTP_USE_TLS", "true").lower() in {"1", "true", "yes"}
    try:
        if use_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=15, context=ssl.create_default_context()) as server:
                server.login(username, password)
                server.send_message(email)
        else:
            with smtplib.SMTP(host, port, timeout=15) as server:
                if use_tls:
                    server.starttls(context=ssl.create_default_context())
                server.login(username, password)
                server.send_message(email)
    except (OSError, smtplib.SMTPException) as exc:
        raise RuntimeError(f"Email delivery failed ({type(exc).__name__}).") from None


def dispatch_accident_alerts(message: str, image_bytes: bytes) -> list[tuple[str, bool, str]]:
    outcomes = []
    if telegram_is_configured():
        try:
            send_telegram_alert(message, image_bytes)
            outcomes.append(("Telegram", True, "Sent"))
        except Exception as exc:
            outcomes.append(("Telegram", False, str(exc)))
    if email_is_configured():
        try:
            send_email_alert("Crash detection: potential accident", message, image_bytes)
            outcomes.append(("Email", True, "Sent"))
        except Exception as exc:
            outcomes.append(("Email", False, str(exc)))
    if not outcomes:
        outcomes.append(("Alerts", False, "No alert channel configured"))
    return outcomes


with st.sidebar:
    st.markdown('<div class="eyebrow">IMPACT / CONTROL</div>', unsafe_allow_html=True)
    app_page = st.selectbox("Workspace", ["Detection", "Admin"], key="app_page")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">APPEARANCE</div>', unsafe_allow_html=True)
    light_mode = st.toggle("Light mode", key="light_mode")

model_path = Path(st.session_state["model_checkpoint"]).expanduser()
confidence = st.session_state["inference_confidence"]
image_size = st.session_state["inference_image_size"]

if light_mode:
    st.markdown(
        """
        <style>
        :root { color-scheme:light; --ink:#172b3a; --muted:#506777; --panel:#ffffff; --line:#d4e0e8; --accent:#087e96; --lime:#397c19; --rust:#bb3d2b; }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] { background:radial-gradient(ellipse at 76% -8%,#dff3f6 0%,#f5f9fc 43%,#edf3f7 100%); color:#172b3a; }
        [data-testid="stHeader"] { background:rgba(245,249,252,.94); }
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"] { background:#e7f0f5 !important; color:#172b3a !important; border-right:1px solid #cfdee7; }
        .stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6,
        .stApp p,.stApp label,.stApp li,.stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,[data-testid="stSidebar"] label { color:#172b3a !important; }
        .stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p,
        .stApp .small-note,.stApp .hero-copy { color:#506777 !important; }
        .stApp .eyebrow { color:#08758a !important; }
        .stApp .section-label,.stApp .metric-label { color:#426273 !important; }
        [data-testid="stSidebar"] .section-label,.stApp .section-label { color:#426273 !important; }
        .hero-title { color:#132b3a !important; }
        .hero-title span { color:#087e96 !important; }
        .pill { background:#e1f4f6; border-color:#9dd9df; color:#075d70; }
        .surface,.metric-card,
        [data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(145deg,#ffffff,#f4f8fb); border-color:#d0dfe8 !important; box-shadow:0 8px 26px rgba(31,64,82,.07); }
        .metric-value { color:#172b3a !important; }
        .metric-value.lime { color:#397c19 !important; }
        .metric-value.alert { color:#bb3d2b !important; }
        [data-testid="stMetric"] { background:#fff !important; border-color:#d4e0e8 !important; }
        [data-testid="stMetricLabel"] p { color:#506777 !important; }
        [data-testid="stMetricValue"] { color:#172b3a !important; }
        [data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
        [data-baseweb="input"] input { background:#fff !important; color:#172b3a !important; caret-color:#087e96; }
        [data-testid="stSelectbox"] input[role="combobox"],
        [data-testid="stMultiSelect"] input[role="combobox"] { background:#fff !important; color:#172b3a !important; -webkit-text-fill-color:#172b3a !important; }
        [data-testid="stTextInput"] [data-baseweb="input"] > div,
        [data-testid="stNumberInput"] [data-baseweb="input"] > div,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,[data-baseweb="select"] > div { background:#fff !important; border-color:#bcced9 !important; }
        [data-testid="stSelectbox"] [role="group"],
        [data-testid="stSelectbox"] [role="combobox"] { background:#fff !important; border-color:#bcced9 !important; color:#172b3a !important; }
        [data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-testid="stMultiSelect"] [data-baseweb="select"] * { color:#172b3a !important; }
        [data-testid="stFileUploaderDropzone"] { background:radial-gradient(ellipse at 50% 0%,rgba(28,150,170,.08),transparent 72%),linear-gradient(145deg,#fff,#f2f7fa) !important; border-color:#83b8c2 !important; }
        [data-testid="stFileUploaderDropzone"]:hover { background:#edf9fa !important; }
        [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploaderDropzoneInstructions"] span { color:#506777 !important; -webkit-text-fill-color:#506777 !important; }
        html body .stApp [data-testid="stFileUploader"] button p,
        html body .stApp [data-testid="stFileUploader"] button [data-testid="stIconMaterial"] { color:#f4fbff !important; -webkit-text-fill-color:#f4fbff !important; }
        [role="radiogroup"][aria-label="Detection mode"] { background:#e1eaf0 !important; border:1px solid #cad8e1 !important; border-radius:10px; }
        [role="radiogroup"][aria-label="Detection mode"] button { background:transparent !important; color:#344c5b !important; border-color:#d1dce4 !important; }
        [role="radiogroup"][aria-label="Detection mode"] button p { color:#344c5b !important; }
        [role="radiogroup"][aria-label="Detection mode"] button[aria-checked="true"] { background:#fff !important; color:#075d70 !important; box-shadow:0 1px 4px #102b3a20; }
        [role="radiogroup"][aria-label="Detection mode"] button[aria-checked="true"] p { color:#075d70 !important; }
        .stApp .surface[style*="min-height"] > div > div:nth-child(2) { color:#172b3a !important; }
        .stApp .surface[style*="min-height"] > div > div:nth-child(2) * { color:#172b3a !important; }
        .stApp .surface[style*="min-height"] > div > div:first-child { color:#08758a !important; }
        [data-testid="stBaseButton-primary"]:disabled { background:#dce8ef !important; color:#526777 !important; border-color:#c6d6e0 !important; box-shadow:none !important; opacity:1 !important; }
        [data-testid="stBaseButton-primary"]:disabled p,
        [data-testid="stBaseButton-primary"]:disabled span { color:#526777 !important; -webkit-text-fill-color:#526777 !important; }
        [data-testid="stBaseButton-primary"]:disabled [data-testid="stIconMaterial"] { color:#526777 !important; }
        [data-testid="stAlert"] { border:1px solid #d3e0e8; }
        [data-testid="stAlert"] p { color:#172b3a !important; }
        [data-testid="stDataFrame"] { border-color:#d5e0e8; }
        .footer { color:#506777 !important; border-color:#d5e0e8; }
        </style>
        """,
        unsafe_allow_html=True,
    )

if app_page == "Admin":
    st.markdown('<div class="eyebrow">SYSTEM MANAGEMENT / ADMIN</div>', unsafe_allow_html=True)
    st.title("Admin console")
    st.caption("Model configuration, inference logistics, alert integrations, and recent scan records.")

    st.markdown("### Model and inference")
    settings_left, settings_right = st.columns(2, gap="large")
    with settings_left:
        st.text_input(
            "Model checkpoint path",
            key="admin_checkpoint_path",
            value=st.session_state["model_checkpoint"],
            help="Path to the local Ultralytics .pt checkpoint.",
        )
        if "admin_checkpoint_path" in st.session_state:
            st.session_state["model_checkpoint"] = st.session_state["admin_checkpoint_path"]
        model_path = Path(st.session_state["model_checkpoint"]).expanduser()
        if model_path.is_file():
            st.success(f"Checkpoint ready · {model_path.name}")
        else:
            st.warning("Checkpoint not found. Update the path to a valid .pt file.")
        st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(st.session_state["inference_confidence"]),
            step=0.05,
            key="admin_confidence",
        )
        if "admin_confidence" in st.session_state:
            st.session_state["inference_confidence"] = st.session_state["admin_confidence"]
        st.select_slider(
            "Input resolution",
            options=[320, 480, 640, 800, 1024],
            value=st.session_state["inference_image_size"],
            key="admin_image_size",
        )
        if "admin_image_size" in st.session_state:
            st.session_state["inference_image_size"] = st.session_state["admin_image_size"]

    with settings_right:
        with st.container(border=True):
            st.markdown("#### Detection classes")
            for label, color in [("ACCIDENT", "#d94c39"), ("PERSON", "#4586a5"), ("VEHICLE", "#4a9b63")]:
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:9px;margin:12px 0;color:var(--ink);font:650 12px ui-monospace,monospace">'
                    f'<span style="width:9px;height:9px;border-radius:50%;background:{color}"></span>{label}</div>',
                    unsafe_allow_html=True,
                )
        with st.container(border=True):
            st.markdown("#### Runtime logistics")
            st.write("**Inference:** local device · **Engine:** Ultralytics YOLO")
            st.write("**Image formats:** JPG, JPEG, PNG, WEBP, BMP")
            st.write("**Video formats:** MP4, AVI, MOV, MKV")
            st.write("**Upload limit:** 200 MB per file")
            st.caption("Model detections are automated estimates and require human review.")

    st.markdown("### Alert integrations")
    alert_cols = st.columns(2)
    with alert_cols[0]:
        st.metric("Telegram", "Configured" if telegram_is_configured() else "Not configured")
    with alert_cols[1]:
        st.metric("Email", "Configured" if email_is_configured() else "Not configured")
    st.caption("Set credentials in .streamlit/secrets.toml or environment variables. Secrets are not displayed here.")
    st.info("Alerts are sent only after an accident detection. Video alerts require a sustained detection across consecutive frames.")

    st.markdown("### Scan history")
    history = st.session_state["scan_history"]
    if not history:
        st.caption("Completed image and video results will appear here during this session.")
    else:
        history_labels = [
            f"{entry['timestamp']} · {entry['kind']} · {entry['filename']} · {entry['summary']}"
            for entry in history
        ]
        selected_history_index = st.selectbox(
            "Select a result",
            range(len(history)),
            format_func=lambda index: history_labels[index],
            key="admin_history_selection",
        )
        selected_entry = history[selected_history_index]
        st.caption(selected_entry["timestamp"])
        if selected_entry.get("image"):
            st.image(selected_entry["image"], caption=selected_entry["summary"], width="stretch")
        else:
            st.info(selected_entry["summary"])
        if selected_entry.get("alerts"):
            st.write(" · ".join(selected_entry["alerts"]))
        with st.expander(f"Recent records · {len(history)}"):
            for entry in history:
                st.caption(f"{entry['timestamp']} · {entry['kind']} · {entry['filename']} · {entry['summary']}")
        if st.button("Clear scan history", icon=":material/delete:"):
            st.session_state["scan_history"] = []
            st.session_state["selected_history_id"] = None
            st.rerun()
    st.stop()

# Main header
hero_left, hero_right = st.columns([1.55, 1], vertical_alignment="center")
with hero_left:
    st.markdown('<div class="eyebrow">IMPACT / COMPUTER VISION SYSTEM</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Crash<span>_</span><br>Detection.</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy">A local-first vision console for spotting accidents, people, and vehicles.</div>', unsafe_allow_html=True)
with hero_right:
    model_status = "MODEL ONLINE" if model_path.is_file() else "MODEL OFFLINE"
    status_dot = '<span class="dot"></span>' if model_path.is_file() else '<span class="dot" style="background:#ff806e"></span>'
    st.markdown(
        f'<div style="text-align:right"><span class="pill">{status_dot} {model_status} · YOLO</span>'
        '<div class="small-note" style="margin-top:12px">INFERENCE · LOCAL DEVICE<br>CLASSES · 03</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)
mode = st.segmented_control(
    "Detection mode",
    options=["Image scan", "Video scan", "Live CCTV"],
    default="Image scan",
    label_visibility="collapsed",
    width="stretch",
    key="detection_mode",
)

if mode == "Image scan":
    input_col, control_col = st.columns([1.35, 0.85], gap="large")
    with input_col:
        st.markdown('<div class="section-label">01 / INPUT IMAGE</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload image", type=SUPPORTED_TYPES, label_visibility="collapsed", key="image_uploader"
        )
        if uploaded_file:
            source_image = Image.open(uploaded_file).convert("RGB")
            st.image(source_image, caption=f"SOURCE // {uploaded_file.name}", width="stretch")
        else:
            st.markdown(
                '<div class="surface" style="min-height:310px;display:flex;align-items:center;justify-content:center;text-align:center">'
                '<div><div style="font:700 11px ui-monospace,monospace;letter-spacing:.16em;color:#45d7e8">DROP ZONE / 01</div>'
                '<div style="font-size:1.35rem;font-weight:750;margin-top:14px;color:#e8eef2">Ready for input</div>'
                '<div class="small-note" style="margin-top:8px">JPG · PNG · WEBP · BMP</div></div></div>',
                unsafe_allow_html=True,
            )
    with control_col:
        st.markdown('<div class="section-label">02 / DETECTION PIPELINE</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="surface"><div style="font-size:1.08rem;font-weight:750;margin-bottom:8px">YOLO object scan</div>'
            '<div class="small-note">ACCIDENT &nbsp; / &nbsp; PERSON &nbsp; / &nbsp; VEHICLE</div>'
            '<div style="border-top:1px solid #243442;margin:18px 0 14px"></div>'
            '<div class="small-note">Results stay on this device. Alerts only send when a channel is configured.</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        can_run = uploaded_file is not None and model_path.is_file()
        run_clicked = st.button("Run image scan", type="primary", icon=":material/play_arrow:", width="stretch", disabled=not can_run)
        if not model_path.is_file():
            st.caption("Checkpoint unavailable · update the path in model settings.")
        elif uploaded_file is None:
            st.caption("Add an image to arm the scan.")

        if run_clicked:
            try:
                with st.spinner("Running YOLO inference…"):
                    detector = cached_model(str(model_path.resolve()), model_path.stat().st_mtime)
                    started = time.perf_counter()
                    prediction = detector.predict(source=source_image, conf=confidence, imgsz=image_size, verbose=False)[0]
                    elapsed = time.perf_counter() - started
                    annotated_rgb = prediction.plot()[..., ::-1].copy()
                    output = io.BytesIO()
                    Image.fromarray(annotated_rgb).save(output, format="PNG")
                    detections = []
                    for box in prediction.boxes:
                        class_id = int(box.cls[0].item())
                        score = float(box.conf[0].item())
                        x1, y1, x2, y2 = [round(value, 1) for value in box.xyxy[0].tolist()]
                        names = detector.names
                        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                        detections.append({"Class": str(class_name).upper(), "Confidence": score, "Box (x₁, y₁, x₂, y₂)": f"{x1}, {y1}, {x2}, {y2}"})
                    accident_detections = [item for item in detections if item["Class"] == "ACCIDENT"]
                    alert_outcomes = []
                    if accident_detections:
                        alert_text = alert_message(
                            uploaded_file.name,
                            len(accident_detections),
                            max(item["Confidence"] for item in accident_detections),
                        )
                        alert_outcomes = dispatch_accident_alerts(alert_text, output.getvalue())
                    st.session_state["analysis"] = {
                        "image": output.getvalue(),
                        "detections": detections,
                        "elapsed": elapsed,
                        "filename": uploaded_file.name,
                        "alert_outcomes": alert_outcomes,
                    }
                    image_summary = (
                        f"{len(accident_detections)} accident(s) detected"
                        if accident_detections
                        else "No accident detected"
                    )
                    history_alerts = [
                        f"{channel} alert {'sent' if delivered else 'not sent'}"
                        for channel, delivered, _detail in alert_outcomes
                    ]
                    add_history_entry({
                        "kind": "IMAGE",
                        "filename": uploaded_file.name,
                        "summary": image_summary,
                        "image": output.getvalue(),
                        "alerts": history_alerts,
                    })
            except ImportError:
                st.error("Ultralytics unavailable. Install requirements and restart the app.")
            except Exception as exc:
                st.error(f"Could not run detection: {exc}")

elif mode == "Video scan":
    st.markdown('<div class="section-label">01 / VIDEO INPUT</div>', unsafe_allow_html=True)
    video_col, video_info = st.columns([1.2, 0.8], gap="large")
    with video_col:
        uploaded_video = st.file_uploader(
            "Upload prerecorded video", type=SUPPORTED_VIDEO_TYPES, key="video_uploader"
        )
    with video_info:
        st.markdown(
            '<div class="surface"><div style="font-weight:750;margin-bottom:7px">Frame-by-frame analysis</div>'
            '<div class="small-note">MP4 · AVI · MOV · MKV<br>Accident alerts require a sustained detection across consecutive frames.</div></div>',
            unsafe_allow_html=True,
        )
    if uploaded_video is not None and st.button("Run video scan", type="primary", icon=":material/play_arrow:", width="stretch", disabled=not model_path.is_file()):
        temp_path = None
        cap = None
        try:
            suffix = Path(uploaded_video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded_video.getvalue())
                temp_path = temp_file.name
            cap = cv2.VideoCapture(temp_path)
            if not cap.isOpened():
                st.error("Could not open this video file.")
            else:
                detector = cached_model(str(model_path.resolve()), model_path.stat().st_mtime)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                video_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                progress = st.progress(0)
                frame_display = st.empty()
                status = st.empty()
                st.markdown("### Live accident results")
                with st.container(border=True):
                    latest_accident_frame = st.empty()
                    latest_accident_frame.info(
                        "No accident frame detected yet. Captured frames and details will appear here during the scan."
                    )
                    accident_details_summary = st.empty()
                    accident_details_display = st.empty()
                    accident_frame_gallery = st.empty()
                consecutive_accident_frames = 0
                frame_number = 0
                negative_frames = 0
                active_incident = None
                incidents = []
                accident_frame_records = []
                recent_accident_frames = []
                while True:
                    success, frame = cap.read()
                    if not success:
                        break
                    frame_number += 1
                    prediction = detector.predict(source=frame, conf=confidence, imgsz=image_size, verbose=False)[0]
                    accident_boxes = []
                    for box in prediction.boxes:
                        class_id = int(box.cls[0].item())
                        score = float(box.conf[0].item())
                        names = detector.names
                        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                        if str(class_name).upper() == "ACCIDENT":
                            coordinates = [round(float(value), 1) for value in box.xyxy[0].tolist()]
                            accident_boxes.append({
                                "confidence": score,
                                "coordinates": coordinates,
                                "class": str(class_name).upper(),
                            })
                    annotated_frame = prediction.plot()
                    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_display.image(frame_rgb, channels="RGB", caption=f"Video frame {frame_number}", width="stretch")
                    if total_frames > 0:
                        progress.progress(min(frame_number / total_frames, 1.0))

                    if accident_boxes:
                        negative_frames = 0
                        consecutive_accident_frames += 1
                        if active_incident is None:
                            active_incident = {
                                "best_confidence": 0.0,
                                "best_frame_number": frame_number,
                                "image": None,
                                "alert_outcomes": [],
                                "alerted": False,
                                "detections": [],
                            }
                        frame_confidence = max(item["confidence"] for item in accident_boxes)
                        frame_time = frame_number / video_fps if video_fps > 0 else None
                        for item in accident_boxes:
                            x1, y1, x2, y2 = item["coordinates"]
                            accident_frame_records.append({
                                "Frame": frame_number,
                                "Time (s)": round(frame_time, 2) if frame_time is not None else "—",
                                "Class": item["class"],
                                "Confidence": item["confidence"],
                                "X1": x1,
                                "Y1": y1,
                                "X2": x2,
                                "Y2": y2,
                            })
                        active_incident["detections"].extend(accident_frame_records[-len(accident_boxes):])

                        # Update the result area on every positive frame, without waiting
                        # for the incident confirmation window or full video completion.
                        latest_accident_frame.image(
                            frame_rgb,
                            channels="RGB",
                            caption=(
                                f"Accident detected · frame {frame_number} · "
                                f"{frame_confidence:.0%} confidence"
                            ),
                            width="stretch",
                        )
                        frame_encoded_ok, frame_encoded = cv2.imencode(
                            ".jpg",
                            annotated_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 78],
                        )
                        if frame_encoded_ok:
                            recent_accident_frames.append({
                                "frame_number": frame_number,
                                "confidence": frame_confidence,
                                "image": frame_encoded.tobytes(),
                            })
                            del recent_accident_frames[:-6]
                            with accident_frame_gallery.container():
                                st.caption("Recent accident frames")
                                gallery_columns = st.columns(3)
                                for gallery_index, captured_frame in enumerate(recent_accident_frames):
                                    with gallery_columns[gallery_index % 3]:
                                        st.image(
                                            captured_frame["image"],
                                            caption=(
                                                f"Frame {captured_frame['frame_number']} · "
                                                f"{captured_frame['confidence']:.0%} confidence"
                                            ),
                                            width="stretch",
                                        )
                        if len(accident_frame_records) == 1 or len(accident_frame_records) % 10 == 0:
                            accident_details_summary.caption(
                                f"{len(accident_frame_records)} accident detection(s) across "
                                f"{len({record['Frame'] for record in accident_frame_records})} frame(s). "
                                "Coordinates are pixel boxes: X1, Y1, X2, Y2."
                            )
                            accident_details_display.dataframe(
                                accident_frame_records,
                                height=360,
                                hide_index=True,
                                column_config={
                                    "Confidence": st.column_config.ProgressColumn(
                                        "Confidence", min_value=0, max_value=1, format="%.0%%"
                                    )
                                },
                            )
                        if frame_confidence >= active_incident["best_confidence"]:
                            encoded_ok, encoded = cv2.imencode(".png", annotated_frame)
                            if encoded_ok:
                                active_incident["best_confidence"] = frame_confidence
                                active_incident["best_frame_number"] = frame_number
                                active_incident["image"] = encoded.tobytes()
                        if consecutive_accident_frames >= 3 and not active_incident["alerted"]:
                            event_number = len(incidents) + 1
                            coordinate_summary = "; ".join(
                                f"({item['coordinates'][0]}, {item['coordinates'][1]}, "
                                f"{item['coordinates'][2]}, {item['coordinates'][3]})"
                                for item in accident_boxes
                            )
                            message = alert_message(
                                f"{uploaded_video.name} · incident {event_number} · frame {frame_number}",
                                len(accident_boxes),
                                frame_confidence,
                            )
                            message += (
                                f"\nFrame number: {frame_number}"
                                + (f"\nVideo time: {frame_time:.2f} seconds" if frame_time is not None else "")
                                + f"\nBounding boxes (x1, y1, x2, y2): {coordinate_summary}"
                            )
                            alert_image_ok, alert_image = cv2.imencode(".png", annotated_frame)
                            active_incident["alert_outcomes"] = dispatch_accident_alerts(
                                message,
                                alert_image.tobytes() if alert_image_ok else active_incident["image"],
                            )
                            active_incident["alerted"] = True
                            for channel, delivered, detail in active_incident["alert_outcomes"]:
                                if channel == "Alerts" and not delivered:
                                    st.toast(
                                        "Accident detected, but no alert channels are configured.",
                                        icon="⚠️",
                                    )
                                elif delivered:
                                    st.toast(
                                        f"{channel} alert sent for incident {event_number}.",
                                        icon="✅",
                                    )
                                else:
                                    st.toast(
                                        f"{channel} alert failed for incident {event_number}: {detail}",
                                        icon="⚠️",
                                    )
                    else:
                        consecutive_accident_frames = 0
                        if active_incident is not None:
                            negative_frames += 1
                            # Brief model dropouts remain part of the same incident.
                            if negative_frames >= 5:
                                incidents.append(active_incident)
                                active_incident = None
                                negative_frames = 0
                    status.caption(f"Processed frame {frame_number}" + (f" of {total_frames}" if total_frames > 0 else ""))
                progress.progress(1.0)

                if active_incident is not None:
                    incidents.append(active_incident)

                if incidents:
                    st.markdown("### Accident key frames")
                    st.caption(
                        "One strongest-confidence frame for each detected accident incident. "
                        "Frame numbers refer to the original video."
                    )
                    incident_columns = st.columns(2, gap="large")
                    for incident_number, incident in enumerate(incidents, start=1):
                        incident_frames = sorted({
                            detection["Frame"]
                            for detection in incident["detections"]
                        })
                        frame_ranges = []
                        if incident_frames:
                            range_start = range_end = incident_frames[0]
                            for detected_frame in incident_frames[1:]:
                                if detected_frame == range_end + 1:
                                    range_end = detected_frame
                                else:
                                    frame_ranges.append((range_start, range_end))
                                    range_start = range_end = detected_frame
                            frame_ranges.append((range_start, range_end))
                        detected_frames_text = ", ".join(
                            str(start) if start == end else f"{start}–{end}"
                            for start, end in frame_ranges
                        ) or str(incident["best_frame_number"])

                        with incident_columns[(incident_number - 1) % 2]:
                            with st.container(border=True):
                                st.image(
                                    incident["image"],
                                    caption=(
                                        f"Incident {incident_number} · key frame "
                                        f"{incident['best_frame_number']} · "
                                        f"{incident['best_confidence']:.0%} confidence"
                                    ),
                                    width="stretch",
                                )
                                st.caption(f"Accident detected in frame(s): {detected_frames_text}")
                                if incident["alert_outcomes"]:
                                    alert_status = " · ".join(
                                        f"{channel} sent" if delivered
                                        else f"{channel} not sent: {_detail}"
                                        for channel, delivered, _detail in incident["alert_outcomes"]
                                    )
                                    st.caption(f"Alerts · {alert_status}")
                                elif not incident["alerted"]:
                                    st.caption("No alert sent · detection was not sustained for confirmation.")

                if incidents:
                    for incident_number, incident in enumerate(incidents, start=1):
                        history_alerts = [
                            f"{channel} alert sent" if delivered
                            else f"{channel} alert not sent: {_detail}"
                            for channel, delivered, _detail in incident["alert_outcomes"]
                        ]
                        if not incident["alerted"]:
                            history_alerts.append("Alert not sent · detection was not sustained")
                        add_history_entry({
                            "kind": "VIDEO",
                            "filename": f"{uploaded_video.name} · frame {incident['best_frame_number']}",
                            "summary": f"Incident {incident_number} · frame {incident['best_frame_number']}",
                            "image": incident["image"],
                            "alerts": history_alerts,
                        })
                else:
                    add_history_entry({
                        "kind": "VIDEO",
                        "filename": uploaded_video.name,
                        "summary": "No accident detected",
                        "image": None,
                        "alerts": [],
                    })

                if incidents:
                    st.success(
                        f"Video scan complete · {len(incidents)} incident(s) recorded. "
                        "The live evidence and frame details remain visible above."
                    )
                else:
                    st.info("Video scan complete. No accident detections were found.")
                if accident_frame_records:
                    accident_details_summary.caption(
                        f"{len(accident_frame_records)} accident detection(s) across "
                        f"{len({record['Frame'] for record in accident_frame_records})} frame(s). "
                        "Coordinates are pixel boxes: X1, Y1, X2, Y2."
                    )
                    accident_details_display.dataframe(
                        accident_frame_records,
                        height=360,
                        hide_index=True,
                        column_config={
                            "Confidence": st.column_config.ProgressColumn(
                                "Confidence", min_value=0, max_value=1, format="%.0%%"
                            )
                        },
                    )
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
        finally:
            if cap is not None:
                cap.release()
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

else:
    st.markdown('<div class="section-label">LIVE INPUT / CAMERA FEED</div>', unsafe_allow_html=True)
    cctv_info, cctv_status = st.columns([1.2, 0.8], gap="large")
    with cctv_info:
        st.markdown("## Live CCTV Detection")
        st.caption("Start your CCTV cam to run YOLO inference on live frames. Accident alerts will be added after the feed is verified.")
    with cctv_status:
        st.markdown(
            '<div class="surface"><div class="eyebrow">STREAM STATUS</div>'
            '<div style="font-size:1.08rem;font-weight:750;margin:10px 0 6px">Waiting for camera</div>'
            '<div class="small-note">Allow camera access in your browser to begin live inference.</div></div>',
            unsafe_allow_html=True,
        )
    if not model_path.is_file():
        st.warning("Set a valid best.pt checkpoint path in model settings.")
    else:
        try:
            live_detector = cached_model(str(model_path.resolve()), model_path.stat().st_mtime)
            webrtc_streamer(
                key="live-webcam",
                video_processor_factory=lambda: LiveWebcamProcessor(live_detector, confidence, image_size),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
        except Exception as exc:
            st.error(f"Could not initialize live camera: {exc}")

analysis = st.session_state.get("analysis")
if analysis:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">03 / RESULTS</div>', unsafe_allow_html=True)
    detections = analysis["detections"]
    accident_count = sum(item["Class"] == "ACCIDENT" for item in detections)
    person_count = sum(item["Class"] == "PERSON" for item in detections)
    vehicle_count = sum(item["Class"] == "VEHICLE" for item in detections)
    st.caption(f"{analysis['filename']} · Completed in {analysis['elapsed']:.2f}s")
    summary_metrics = st.columns(3)
    summary_metrics[0].metric("Accidents", accident_count)
    summary_metrics[1].metric("People", person_count)
    summary_metrics[2].metric("Vehicles", vehicle_count)

    result_col, summary_col = st.columns([1.55, 0.85], gap="large", vertical_alignment="top")
    with result_col:
        st.image(analysis["image"], caption=f"ANNOTATED · {analysis['filename']}", width="stretch")
    with summary_col:
        with st.container(border=True):
            st.markdown('<div class="section-label">SCAN STATUS</div>', unsafe_allow_html=True)

            if accident_count:
                st.warning("Potential accident detected. Verify manually.", icon=":material/warning:")
            elif detections:
                st.success("No accident detected.", icon=":material/check_circle:")
            else:
                st.info("No objects detected at this threshold.", icon=":material/info:")

        alert_outcomes = analysis.get("alert_outcomes", [])
        if alert_outcomes:
            alert_summary = " · ".join(
                f"{channel} {'sent' if delivered else 'not sent'}"
                for channel, delivered, _detail in alert_outcomes
            )
            st.caption(f"Alerts · {alert_summary}")

        st.download_button(
            "Download annotated image",
            data=analysis["image"],
            file_name="crash-detection-result.png",
            mime="image/png",
            icon=":material/download:",
            width="stretch",
        )
        if detections:
            with st.expander(f"Detection details · {len(detections)}", icon=":material/visibility:"):
                compact_detections = [
                    {"Object": item["Class"], "Confidence": item["Confidence"]}
                    for item in detections
                ]
                st.dataframe(
                    compact_detections,
                    hide_index=True,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence", min_value=0, max_value=1, format="%.0%%"
                        )
                    },
                )

st.markdown('<div class="footer">AI predictions may be inaccurate · Not for emergency response or real-time safety decisions.</div>', unsafe_allow_html=True)
