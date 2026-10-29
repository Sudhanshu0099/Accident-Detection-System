<div align="center">

# 🚘 Accident Detection System

### AI-Powered Road Accident Detection with Computer Vision

**An interactive Streamlit application that uses a trained YOLO model to identify potential road accidents in images, recorded videos, and a live webcam feed.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-111F68?style=for-the-badge)
![Computer Vision](https://img.shields.io/badge/AI-Computer%20Vision-6C5CE7?style=for-the-badge)

*Computer vision for road-safety monitoring, with optional email and Telegram notifications.*

</div>

---

## 📌 Overview

The **Accident Detection System** is a Python-based computer vision project designed to detect potential road accidents from visual input. It uses a trained Ultralytics YOLO checkpoint (`best.pt`) to analyse images and video frames, then displays the model's annotated detections in a Streamlit web interface.

The current application (`app.py`) supports image analysis, prerecorded video analysis, and live webcam/CCTV-style detection through `streamlit-webrtc`. Optional Telegram and email integrations can send notifications when the configured detection logic identifies a potential accident.

> **Important:** Model predictions are automated estimates, not confirmation that an accident has occurred. This project is a monitoring aid, not a replacement for human verification or an official emergency-dispatch system.

## ✨ Features

- 🖼️ **Image detection:** Upload a supported image and view the model's annotated output.
- 🎞️ **Video detection:** Analyse prerecorded videos in supported formats.
- 📹 **Live webcam detection:** Process a camera stream in the browser using WebRTC.
- 🎚️ **Configurable inference:** Adjust the confidence threshold and input resolution.
- 🚨 **Optional notifications:** Send potential-accident notifications through Telegram and/or email when configured.
- 🧾 **Scan history:** Review results recorded during the current application session.
- 📊 **Admin console:** Access model settings, alert integration status, scan history, and detection results.
- 🧠 **Local model inference:** Load the `best.pt` checkpoint locally; the application does not require a hosted model-inference API.

## 🧰 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application logic and inference workflow |
| Streamlit | Interactive web interface |
| Ultralytics YOLO | Object detection using the trained `best.pt` checkpoint |
| OpenCV | Image and video-frame processing |
| Pillow | Image handling |
| streamlit-webrtc | Live webcam/video-stream integration |
| NumPy | Numerical and image-processing support |
| Telegram Bot API | Optional Telegram notifications |
| SMTP | Optional email notifications |

## 🗂️ Project Structure

```text
Accident-Detection-System/
├── app.py                         # Main application: image, video and live webcam detection
├── app_backup.py                  # Older/simplified image-detection version
├── app_backup_org.py              # Earlier fuller version with image and recorded-video detection
├── best.pt                         # Trained YOLO model checkpoint
├── data.yaml                       # Dataset configuration used for model training
├── CrashModel.ipynb                # Jupyter notebook for model-related exploration/work
├── requirements.txt                # Python dependencies
├── .gitignore                      # Excludes local environments and sensitive files
└── .streamlit/
    ├── config.toml                 # Streamlit configuration
    └── secrets.toml.example        # Template for optional alert credentials
```

### What are the three application files for?

| File | Purpose | When to use it |
|---|---|---|
| **`app.py`** | The primary/current app. Includes image detection, prerecorded video analysis, live webcam detection, inference controls, scan history, an admin console, and optional alert integrations. | **Use this file for normal development and running the latest version.** |
| **`app_backup.py`** | An older, simpler image-focused version. It provides image upload and annotated detection, with alert-related code, but does not include the live webcam and prerecorded-video workflow found in the main app. | Keep as a fallback or reference when investigating the image-only implementation. |
| **`app_backup_org.py`** | An earlier, fuller version that supports image and prerecorded-video analysis and alert integrations. It does not contain the live webcam interface included in `app.py`. | Use it as a reference for earlier functionality or to compare changes. |

The backup files are retained for comparison and recovery; they are not required to launch `app.py`. Keep `app.py` as the main entry point unless you deliberately choose to run a backup version.

## ⚙️ Prerequisites

- Python installed on your system.
- Git, if cloning the repository.
- A webcam and browser camera permission for live detection.
- The trained `best.pt` file in the project root, or a valid checkpoint path configured in the app.
- Internet access for installing dependencies and for sending optional Telegram/email notifications.

The model's speed and accuracy depend on the hardware, the trained checkpoint, and the input video quality.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sudhanshu0099/Accident-Detection-System.git
cd Accident-Detection-System
```

If you already have the project locally, open its root folder in VS Code instead.

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, follow your organisation's policy or activate the environment using the appropriate command prompt.

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Confirm the model file is present

Check that `best.pt` is in the project root, alongside `app.py`. The app uses this checkpoint for inference. If the checkpoint is missing, provide a valid model path in the application's model settings.

### 5. Start the application

Run the following command from the project root:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal, commonly `http://localhost:8501`. Open that address in your browser.

## 🧪 How to Use the Application

### Image detection
1. Open the application in your browser.
2. Upload a supported image: **JPG, JPEG, PNG, WEBP, or BMP**.
3. Review the source image and annotated detection output.
4. Adjust the confidence threshold or input resolution in the model settings if needed.
5. Review the result and verify any suspected accident manually.

### Prerecorded video detection
1. Use the prerecorded-video upload area in `app.py`.
2. Upload a supported **MP4, AVI, MOV, or MKV** file.
3. Let the application process the video frames.
4. Review the annotated output and any potential-accident results.

### Live webcam detection
1. Open the **Live CCTV Detection** section in `app.py`.
2. Allow camera access in your browser when prompted.
3. Start the webcam stream using the interface controls.
4. Observe the live detections and verify suspicious frames manually.

Live webcam access depends on browser permissions, device availability, and the environment in which Streamlit is running. A remote deployment may require HTTPS and suitable WebRTC/network configuration.

## 🔔 Optional Alert Configuration

The application can send notifications through Telegram and email when the relevant channel is configured. Alert delivery is best-effort and may fail because of credentials, network connectivity, or provider restrictions.

### 1. Create your local secrets file

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.

**Windows (PowerShell):**
```powershell
Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
```

**macOS/Linux:**
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

### 2. Configure Telegram (optional)

Create a bot through Telegram's **BotFather**, start a conversation with the bot or add it to the intended group, and fill in the following values in `.streamlit/secrets.toml`:

```toml
TELEGRAM_BOT_TOKEN = "your_bot_token"
TELEGRAM_CHAT_ID = "your_chat_id"
```

### 3. Configure email (optional)

For a Gmail SMTP setup, use an app password where required by your account's security settings. Configure the SMTP values in `.streamlit/secrets.toml`:

```toml
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = "587"
SMTP_USERNAME = "your_email@gmail.com"
SMTP_PASSWORD = "your_app_password"
ALERT_FROM_EMAIL = "your_email@gmail.com"
ALERT_TO_EMAIL = "recipient@example.com"
SMTP_USE_TLS = "true"
SMTP_USE_SSL = "false"
```

Use the appropriate SMTP host and settings if you use another email provider.

### 4. Keep credentials private

- Do **not** commit `.streamlit/secrets.toml`, API tokens, passwords, or private credentials.
- The repository includes a `secrets.toml.example` template for reference.
- If credentials are accidentally pushed to GitHub, revoke or rotate them; deleting them in a later commit does not remove them from Git history.
- Restart Streamlit after changing configuration.

## 🧠 Model and Dataset Notes

- `best.pt` is the trained model checkpoint used by the application.
- `data.yaml` describes the dataset configuration and lists the three classes: `accident`, `person`, and `vehicle`.
- The paths in `data.yaml` may refer to the original training machine and should be updated to match your own dataset folders before using it for training or validation.
- `CrashModel.ipynb` is included for model-related notebook work. Open it in Jupyter Notebook or VS Code to inspect its contents.
- This README documents application use; model accuracy should be evaluated on a representative, separately labelled test set before relying on predictions.

## 🛠️ Troubleshooting

| Problem | Things to check |
|---|---|
| `best.pt` not found | Confirm the checkpoint is in the project root or select its correct path in the app. |
| `ModuleNotFoundError` | Activate the intended virtual environment and run `pip install -r requirements.txt`. |
| Webcam does not start | Allow browser camera permission, check that another application is not using the camera, and verify WebRTC/network support. |
| No alert received | Check `.streamlit/secrets.toml`, recipient/chat IDs, SMTP or Telegram settings, and network access. |
| Too many false detections | Adjust the confidence threshold and validate on representative footage; a higher threshold may reduce false positives but can also miss real events. |
| Video is slow | Try a smaller input resolution or a shorter/lower-resolution clip and check CPU/GPU capacity. |

## 🤝 Contributing

Contributions and improvements are welcome. To keep the shared `main` branch stable, use a feature branch and pull request.

1. Clone the repository and create a branch:

   ```bash
   git switch -c feature/your-feature
   ```

2. Make and test your changes.
3. Commit and push your branch:

   ```bash
   git add .
   git commit -m "Describe your change"
   git push -u origin feature/your-feature
   ```

4. Open a pull request on GitHub and describe what changed and how it was tested.

Before committing, check `git status` and ensure that secrets, local environments, and unrelated large files are not included.

## 🔮 Potential Improvements

- Evaluate and document precision, recall, and false-positive rates on a labelled test set.
- Improve temporal validation for live-video detections.
- Add structured logging and exportable detection reports.
- Expand tests for model loading, inference, and notification delivery.
- Improve deployment documentation for secure remote webcam access.

## ⚠️ Disclaimer

This project is intended for educational, demonstration, and road-safety research purposes. It may produce false positives or false negatives. Do not use it as the sole basis for emergency response, law-enforcement action, or other safety-critical decisions. A person must verify suspected incidents and contact the appropriate emergency services when necessary.


Project repository: [Accident-Detection-System](https://github.com/Sudhanshu0099/Accident-Detection-System)

---

<div align="center">

**Built with Python, Streamlit, and computer vision to explore AI-assisted road-safety monitoring.**

</div>
