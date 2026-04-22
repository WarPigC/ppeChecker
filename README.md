---
title: PPE Safety Checker
emoji: 🛡️
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.13.0
app_file: app.py
pinned: false
short_description: Real-time PPE detection using YOLO11.
---

# PPE Safety Checker 🛡️

A professional-grade, real-time object detection application designed to ensure workplace safety by verifying the use of Personal Protective Equipment (PPE). This app utilizes the latest **YOLO11** architecture, optimized for CPU performance via **ONNX**, and deployed as an interactive **Gradio** web interface.

## 🚀 Key Features

- **Real-time Monitoring**: Stream live webcam feed for continuous safety verification.
- **High-Precision Analysis**: Upload static images for detailed inspection of safety gear.
- **Optimized for Speed**: Uses ONNX Runtime for near-instant inference even on standard CPU hardware.
- **Sophisticated UI**: A clean, "classy" interface featuring premium typography (Inter & Playfair Display) and a de-emojified professional aesthetic.

## 🧠 Model Specifications

The application is powered by a specialized version of the **YOLO11** model, specifically fine-tuned for industrial safety environments.

- **Base Architecture**: [YOLO11 (Ultralytics)](https://github.com/ultralytics/ultralytics)
- **Specialized Model**: [melihuzunoglu/ppe-detection](https://huggingface.co/melihuzunoglu/ppe-detection)
- **Detected Classes**:
  - `Helmet` (Hard Hat)
  - `Vest` (Safety Vest)
  - `Person` (Human worker)
  - `No-Helmet` (Safety violation)

## 🛠️ Technology Stack

- **Framework**: [Gradio](https://gradio.app/) for the web interface.
- **Deep Learning**: [Ultralytics YOLO11](https://ultralytics.com/) for object detection.
- **Optimization**: [ONNX Runtime](https://onnxruntime.ai/) for high-performance CPU inference.
- **Hosting**: [Hugging Face Spaces](https://huggingface.co/spaces).

## 💻 Local Setup

To run this project locally, ensure you have Python 3.8+ installed.

1. **Clone the repository**:
   ```bash
   git clone https://huggingface.co/spaces/SlySilver/PPE_Checker
   cd PPE_Checker
   ```

2. **Set up a virtual environment** (using `uv` for speed):
   ```bash
   uv venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   uv pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```

## 🚢 Deployment

The project includes an `upload.py` script to automate deployment to Hugging Face Spaces. It automatically handles model downloading, ONNX conversion, and file synchronization.

```bash
# Ensure your HF_TOKEN is set
export HF_TOKEN="your_huggingface_token"
python upload.py
```

## 📜 Credits

- Model contributed by [Melih Uzunoglu](https://huggingface.co/melihuzunoglu).
- Built with ❤️ by the Google DeepMind team.
