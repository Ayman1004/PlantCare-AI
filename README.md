# 🌿 PlantCare AI – Intelligent Plant Disease Detection

## 📌 Overview

PlantCare AI is an intelligent application that detects and classifies tomato leaf diseases using Deep Learning and Computer Vision.

The application analyzes uploaded leaf images and predicts the corresponding disease or healthy condition using a trained MobileNetV2 model.

## 🎯 Features

- AI-powered tomato leaf disease detection.
- Classification across 10 tomato disease and healthy categories.
- Top 3 prediction results with confidence scores.
- Grad-CAM visualization to explain model predictions.
- Interactive web interface built with Streamlit.
- Analysis history stored using SQLite.

## 🧠 Machine Learning Model

- Architecture: MobileNetV2
- Framework: TensorFlow / Keras
- Image size: 160 × 160
- Validation accuracy: approximately 91%.

## 🛠️ Technologies

- Python
- TensorFlow & Keras
- MobileNetV2
- Streamlit
- OpenCV
- NumPy & Pandas
- SQLite

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/Ayman1004/PlantCare-AI.git
cd PlantCare-AI
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 👨‍💻 Author

Aymane Zoubir

Computer Engineering Student | Software Development & Artificial Intelligence