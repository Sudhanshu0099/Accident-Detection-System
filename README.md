# Impact — Crash Detection UI

A Streamlit interface for running the project's Ultralytics YOLO crash-detection checkpoint on uploaded road images.

## Run locally

1. Install the dependencies from `requirements.txt` in your Python environment.
2. Keep the trained `best.pt` checkpoint next to `app.py` (or set its full path in the app sidebar).
3. Start Streamlit from this folder with `streamlit run app.py`.

The app runs inference locally. Supported image formats: JPG, JPEG, PNG, WEBP, and BMP. Adjust confidence and image resolution in the sidebar, then download the annotated result.

## Automatic accident alerts

When an analyzed image contains at least one `accident` detection above the configured confidence threshold, the app immediately attempts to send an alert through each configured channel. Telegram receives the annotated image and detection summary. Email receives the same summary and image as an attachment. Failed delivery is shown in the result panel; the app does not retry automatically.

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
2. Fill in the Telegram and/or SMTP values. Leave a channel's credentials empty to disable that channel.
3. Restart the app. Channel readiness is shown under **Alert channels** in the sidebar.

For Telegram, create a bot with BotFather, start a conversation with it (or add it to the target group), and set the bot token and destination chat ID. For Gmail SMTP, use an app password rather than your account password. Other SMTP providers can be used by changing `SMTP_HOST` and `SMTP_PORT`.

Alert credentials are never entered into the UI; `.streamlit/secrets.toml` is excluded from Git. Alerts only run when a user clicks **Run detection** on an uploaded image; this app does not currently monitor a live camera or video stream. Model detections are unverified and are not an emergency dispatch service.
