# Accident Detection System

An AI-powered road-safety application using Python, OpenCV, Streamlit, and an Ultralytics YOLO model to identify potential accidents in images, prerecorded videos, and a live camera feed. It can send optional Telegram and email alerts. Model detections are automated estimates and must be verified by a person; this is not an emergency dispatch service.

## Run locally

1. Install dependencies from `requirements.txt` in your Python environment.
2. Keep the trained `best.pt` checkpoint next to `app.py`, or set its full path in the Admin console.
3. From this folder, start the app with `streamlit run app.py`.

The app supports JPG, JPEG, PNG, WEBP, and BMP images, plus MP4, AVI, MOV, and MKV videos. Configure the confidence threshold and input resolution in the Admin console. Inference is performed locally.

## Alert setup

When a potential accident is detected, the app attempts to notify each configured channel. Telegram alerts include the annotated evidence image and detection summary; email alerts include the same image as an attachment.

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
2. Add Telegram and/or SMTP credentials. Leave a channel unconfigured to disable it.
3. Restart the app and check channel status in the Admin console.

For Telegram, create a bot with BotFather, start a conversation with it (or add it to the target group), and configure the bot token and destination chat ID. For Gmail SMTP, use an app password. Other SMTP providers can be configured through `SMTP_HOST` and `SMTP_PORT`.

Keep credentials in `.streamlit/secrets.toml` or environment variables; never enter them into the UI. The secrets file is excluded from Git. Video alerts require an accident detection to persist across consecutive frames. Alerts are best-effort and are not retried automatically.
