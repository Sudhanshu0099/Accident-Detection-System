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

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
    :root { --ink:#e8e7dc; --muted:#a0a697; --panel:#1a211a; --line:#343d32; --leaf:#a8bd91; --leaf-dark:#8fa77a; --rust:#d9876d; }
    .stApp { background:radial-gradient(ellipse at 75% 0%,#20291f 0%,#141a14 42%,#101510 100%); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(16,21,16,.9); }
    [data-testid="stSidebar"] { background:#171d17; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div { padding-top:1.6rem; }
    [data-testid="stSidebar"] h2 { color:var(--ink) !important; }
    [data-baseweb="input"] > div { background:#20271f; border-color:#414b3d; }
    [data-baseweb="input"] input { color:var(--ink); }
    [data-testid="stFileUploader"] button, [data-testid="stBaseButton-primary"] { background:#627d5d; color:#f4f1e8; border:0; }
    [data-testid="stFileUploader"] button:hover, [data-testid="stBaseButton-primary"]:hover { background:#748f6c; color:#fffefa; }
    [data-testid="stFileUploader"] button p { color:#f4f1e8; }
    .block-container { max-width:1320px; padding-top:2.6rem; padding-bottom:3rem; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    h1,h2,h3,p { color:var(--ink); }
    h2 { font-family:'Playfair Display',Georgia,serif; font-weight:600; }
    .eyebrow { color:var(--leaf); font:700 10px 'DM Sans',sans-serif; letter-spacing:.15em; text-transform:uppercase; }
    .hero-title { font-family:'Playfair Display',Georgia,serif; font-size:clamp(2.8rem,5.5vw,5rem); line-height:.99; letter-spacing:-.045em; font-weight:600; margin:.7rem 0 .9rem; color:#e8e7dc; }
    .hero-title span { color:var(--leaf); font-style:italic; }
    .hero-copy { color:#b1b5a8; font-size:1.02rem; max-width:540px; line-height:1.7; }
    .pill { display:inline-flex; align-items:center; gap:8px; background:#263126; border:1px solid #3b4938; color:#c1d2aa; border-radius:999px; padding:8px 13px; font:600 10px 'DM Sans',sans-serif; letter-spacing:.07em; }
    .dot { height:7px; width:7px; border-radius:50%; background:#a8bd91; }
    .section-label { color:#a5ad9b; font:700 10px 'DM Sans',sans-serif; letter-spacing:.13em; text-transform:uppercase; margin:1.1rem 0 .7rem; }
    .surface { background:var(--panel); border:1px solid var(--line); border-radius:13px; padding:22px; box-shadow:0 5px 18px rgba(0,0,0,.12); }
    .metric-card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:17px 18px; min-height:104px; box-shadow:0 4px 14px rgba(0,0,0,.1); }
    .metric-label { color:#a0a697; font:700 10px 'DM Sans',sans-serif; letter-spacing:.1em; text-transform:uppercase; }
    .metric-value { color:#e8e7dc; font-size:1.8rem; line-height:1.15; font-weight:600; margin-top:10px; letter-spacing:-.04em; }
    .metric-value.lime { color:var(--leaf); }
    .metric-value.alert { color:var(--rust); }
    .small-note { color:#a3aa9d; font-size:.84rem; line-height:1.55; }
    .stButton > button { border:0; border-radius:8px; background:#627d5d; color:#fffefa; font-weight:700; min-height:46px; transition:background .15s,transform .15s; }
    .stButton > button:hover { background:#748f6c; color:#fffefa; transform:translateY(-1px); }
    .stButton > button:focus { box-shadow:0 0 0 2px #101510,0 0 0 4px var(--leaf); }
    [data-testid="stFileUploader"] section { background:#1a211a; border:1px dashed #525d4d; border-radius:12px; }
    [data-testid="stFileUploader"] section:hover { border-color:var(--leaf); }
    [data-testid="stImage"] img { border-radius:10px; }
    [data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:11px; padding:12px 14px; }
    [data-testid="stMetricLabel"] p { color:#a0a697; }
    [data-testid="stMetricValue"] { color:#e8e7dc; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background-color:var(--leaf); }
    .footer { border-top:1px solid var(--line); margin-top:3rem; padding-top:1rem; color:#959d8e; font:500 11px 'DM Sans',sans-serif; letter-spacing:.035em; }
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


def render_metric(label: str, value: str, tone: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value {tone}">{value}</div></div>',
        unsafe_allow_html=True,
    )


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
    boundary = "----ImpactCrashAlertBoundary"
    fields = [
        ("chat_id", chat_id.encode()),
        ("caption", message.encode()),
    ]
    body = bytearray()
    for name, value in fields:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(value + b"\r\n")
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="photo"; filename="crash-detection.png"\r\n')
    body.extend(b"Content-Type: image/png\r\n\r\n")
    body.extend(image_bytes + b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            if response.status != 200:
                raise RuntimeError(f"Telegram returned HTTP {response.status}.")
            result = json.loads(response.read().decode("utf-8"))
            if not result.get("ok"):
                raise RuntimeError("Telegram rejected the alert request.")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Telegram returned HTTP {exc.code}.") from None
    except urllib.error.URLError as exc:
        raise RuntimeError("Could not connect to Telegram.") from exc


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
    st.markdown('<div class="eyebrow">MODEL CONFIGURATION</div>', unsafe_allow_html=True)
    st.markdown("## Inference settings")
    st.markdown('<div class="section-label">Checkpoint</div>', unsafe_allow_html=True)
    model_path_input = st.text_input("Checkpoint path", value=str(DEFAULT_MODEL), label_visibility="collapsed")
    model_path = Path(model_path_input).expanduser()
    if model_path.exists():
        st.markdown(f'<div class="small-note">● &nbsp; Loaded · {model_path.name}</div>', unsafe_allow_html=True)
    else:
        st.warning("Checkpoint not found. Set the path to your best.pt file.")

    st.markdown('<div class="section-label">Parameters</div>', unsafe_allow_html=True)
    confidence = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    image_size = st.select_slider("Input resolution", options=[320, 480, 640, 800, 1024], value=640)
    st.markdown("---")
    st.markdown('<div class="section-label">Output classes</div>', unsafe_allow_html=True)
    for label, color in [("ACCIDENT", "#b65d45"), ("PERSON", "#66849a"), ("VEHICLE", "#6e9569")]:
        st.markdown(f'<div style="display:flex;align-items:center;gap:9px;margin:10px 0;color:#d4d8ca;font:600 11px DM Sans,sans-serif"><span style="width:8px;height:8px;border-radius:50%;background:{color}"></span>{label}</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="small-note">LOCAL INFERENCE · NO IMAGE UPLOAD</div>', unsafe_allow_html=True)
    with st.expander("Alert channels"):
        telegram_status = "Configured" if telegram_is_configured() else "Not configured"
        email_status = "Configured" if email_is_configured() else "Not configured"
        st.caption(f"Telegram · {telegram_status}")
        st.caption(f"Email · {email_status}")
        st.caption("Alerts send after an accident detection. Keep credentials in .streamlit/secrets.toml or environment variables.")


# Hero
hero_left, hero_right = st.columns([1.5, 1], vertical_alignment="center")
with hero_left:
    st.markdown('<div class="eyebrow">COMPUTER VISION · ROAD SAFETY</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Crash<br><span>Detection.</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy">YOLO object detection for accidents, people, and vehicles.</div>', unsafe_allow_html=True)
with hero_right:
    st.markdown('<div style="text-align:right;padding-top:1.6rem"><span class="pill"><span class="dot"></span> MODEL ONLINE · YOLO</span></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
upload_col, side_col = st.columns([1.3, 1], gap="large")
with upload_col:
    st.markdown('<div class="section-label">01 / INPUT IMAGE</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload image", type=SUPPORTED_TYPES, label_visibility="collapsed")
    uploaded_video = st.file_uploader("Upload prerecorded video", type=SUPPORTED_VIDEO_TYPES, key="video_uploader")
    if uploaded_file:
        source_image = Image.open(uploaded_file).convert("RGB")
        st.image(source_image, caption=f"INPUT · {uploaded_file.name}", use_container_width=True)
    else:
        st.markdown('<div class="surface" style="min-height:290px;display:flex;align-items:center;justify-content:center;text-align:center"><div><div style="font-size:2.5rem;margin-bottom:12px;color:#a8bd91">⌁</div><div style="font-weight:700;color:#e8e7dc">Awaiting input</div><div class="small-note" style="margin-top:8px">JPG · PNG · WEBP · BMP</div></div></div>', unsafe_allow_html=True)

with side_col:
    st.markdown('<div class="section-label">02 / INFERENCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="surface"><div style="font-size:1.1rem;font-weight:700;margin-bottom:7px">Detection pipeline</div><div class="small-note">Accident · Person · Vehicle</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    can_run = uploaded_file is not None and model_path.is_file()
    run_clicked = st.button("▶  Run detection", type="primary", use_container_width=True, disabled=not can_run)
    if not model_path.is_file():
        st.caption("Checkpoint not found. Update the path in settings.")
    elif uploaded_file is None:
        st.caption("Upload an image to enable inference.")

    if run_clicked:
        try:
            with st.spinner("Running inference…"):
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
        except ImportError:
            st.error("Ultralytics unavailable. Install requirements and restart the app.")
        except Exception as exc:
            st.error(f"Could not run detection: {exc}")

# Prerecorded video inference
if uploaded_video is not None:
    if st.button("Run video detection", type="primary"):
        temp_path = None
        cap = None

        try:
            # Save uploaded video temporarily for OpenCV
            suffix = Path(uploaded_video.name).suffix or ".mp4"

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix
            ) as temp_file:
                temp_file.write(uploaded_video.getvalue())
                temp_path = temp_file.name

            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():
                st.error("Could not open this video file.")
            else:
                detector = cached_model(
                    str(model_path.resolve()),
                    model_path.stat().st_mtime
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )
                progress = st.progress(0)
                frame_display = st.empty()
                status = st.empty()

                consecutive_accident_frames = 0
                alert_sent = False
                frame_number = 0
                alert_outcomes = []

                while True:
                    success, frame = cap.read()
                    if not success:
                        break

                    frame_number += 1

                    prediction = detector.predict(
                        source=frame,
                        conf=confidence,
                        imgsz=image_size,
                        verbose=False
                    )[0]

                    accident_boxes = []

                    for box in prediction.boxes:
                        class_id = int(box.cls[0].item())
                        score = float(box.conf[0].item())
                        names = detector.names

                        class_name = (
                            names.get(class_id, str(class_id))
                            if isinstance(names, dict)
                            else names[class_id]
                        )

                        if str(class_name).upper() == "ACCIDENT":
                            accident_boxes.append(score)

                    if accident_boxes:
                        consecutive_accident_frames += 1
                    else:
                        consecutive_accident_frames = 0

                    # Display the annotated frame in Streamlit
                    annotated_frame = prediction.plot()
                    frame_rgb = cv2.cvtColor(
                        annotated_frame, cv2.COLOR_BGR2RGB
                    )
                    frame_display.image(
                        frame_rgb,
                        channels="RGB",
                        caption=f"Video frame {frame_number}"
                    )

                    if total_frames > 0:
                        progress.progress(
                            min(frame_number / total_frames, 1.0)
                        )

                    # Send one alert after 3 consecutive positive frames
                    if (
                        consecutive_accident_frames >= 3
                        and not alert_sent
                    ):
                        success, encoded = cv2.imencode(
                            ".png", annotated_frame
                        )

                        if success:
                            message = alert_message(
                                uploaded_video.name,
                                len(accident_boxes),
                                max(accident_boxes)
                            )

                            alert_outcomes = dispatch_accident_alerts(
                                message, encoded.tobytes()
                            )
                            alert_sent = True

                            for channel, delivered, detail in alert_outcomes:
                                if delivered:
                                    st.success(
                                        f"{channel} alert sent."
                                    )
                                else:
                                    st.error(
                                        f"{channel} alert failed: {detail}"
                                    )

                    status.caption(
                        f"Processed frame {frame_number}"
                        + (
                            f" of {total_frames}"
                            if total_frames > 0 else ""
                        )
                    )

                progress.progress(1.0)

                if alert_sent:
                    st.warning(
                        "Potential accident detected in the video. "
                        "Review the evidence manually."
                    )
                else:
                    st.info(
                        "Video processing finished. No sustained "
                        "ACCIDENT detection triggered an alert."
                    )

        except Exception as exc:
            st.error(f"Video processing failed: {exc}")

        finally:
            if cap is not None:
                cap.release()

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

analysis = st.session_state.get("analysis")
if analysis:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">03 / RESULTS</div>', unsafe_allow_html=True)
    detections = analysis["detections"]
    accident_count = sum(item["Class"] == "ACCIDENT" for item in detections)
    person_count = sum(item["Class"] == "PERSON" for item in detections)
    vehicle_count = sum(item["Class"] == "VEHICLE" for item in detections)
    top_confidence = max((item["Confidence"] for item in detections), default=0.0)
    metric_cols = st.columns(4)
    with metric_cols[0]:
        render_metric("Crash events", str(accident_count), "alert" if accident_count else "lime")
    with metric_cols[1]:
        render_metric("People", str(person_count))
    with metric_cols[2]:
        render_metric("Vehicles", str(vehicle_count))
    with metric_cols[3]:
        render_metric("Top confidence", f"{top_confidence:.0%}" if detections else "—", "lime")

    st.markdown("<br>", unsafe_allow_html=True)
    result_col, detail_col = st.columns([1.5, 1], gap="large")
    with result_col:
        st.image(analysis["image"], caption=f"ANNOTATED · {analysis['filename']}", use_container_width=True)
    with detail_col:
        st.markdown(f'<div class="pill"><span class="dot"></span> COMPLETE · {analysis["elapsed"]:.2f}s</div>', unsafe_allow_html=True)
        if accident_count:
            st.warning(f"Potential accident detected · {accident_count} instance{'s' if accident_count != 1 else ''}. Verify manually.")
            for channel, delivered, detail in analysis.get("alert_outcomes", []):
                if delivered:
                    st.success(f"{channel} alert sent.")
                else:
                    st.error(f"{channel}: {detail}")
        elif detections:
            st.success("No accident detected. Other objects listed below.")
        else:
            st.info("No detections above threshold.")
        if detections:
            st.markdown('<div class="section-label">Detections</div>', unsafe_allow_html=True)
            st.dataframe(detections, hide_index=True, use_container_width=True, column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.0%%")})
        else:
            st.markdown('<div class="small-note">Try a lower confidence threshold.</div>', unsafe_allow_html=True)

    st.download_button("↓  Download annotated image", data=analysis["image"], file_name="crash-detection-result.png", mime="image/png")

st.markdown('<div class="footer">AI predictions may be inaccurate · Not for emergency response or real-time safety decisions.</div>', unsafe_allow_html=True)
