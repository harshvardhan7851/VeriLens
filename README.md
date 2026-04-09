# 🧠 VeriLens AI — Image Manipulation Detection System

VeriLens AI is an **explainable deep learning application** that detects whether an image is **real or manipulated** using transfer learning and visual explanation techniques.

---

## 🚀 Overview

With the rise of deepfakes and digital manipulation, verifying image authenticity has become critical. VeriLens AI leverages a pretrained deep learning model to classify images and provides **visual explanations (Grad-CAM)** to highlight suspicious regions.

---

## ✨ Features

* 📤 Upload any image (JPG, PNG)
* 🤖 AI-based classification (Real vs Fake)
* 📊 Confidence score visualization
* 🔍 Grad-CAM heatmap for model explainability
* ⚡ Fast and efficient inference using MobileNetV2
* 🌐 Interactive web app using Streamlit

---

## 🧠 Tech Stack

* **Deep Learning**: TensorFlow, Keras
* **Model**: MobileNetV2 (Transfer Learning)
* **Image Processing**: OpenCV, PIL
* **Frontend/UI**: Streamlit
* **Visualization**: Matplotlib

---

## 🏗️ Project Structure

```
VeriLens AI/
│
├── data/
│   ├── real/
│   └── fake/
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   └── predict.py
│
├── app/
│   └── app.py
│
├── models/
│   └── model.h5
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/harshvardhan7851/verilens-ai.git
cd verilens-ai
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the application

```bash
streamlit run app/app.py
```

---

## 📸 How It Works

1. Upload an image
2. Model processes and predicts authenticity
3. Confidence score is displayed
4. Grad-CAM highlights regions influencing the decision

---

## 📊 Model Details

* Architecture: MobileNetV2 (pretrained on ImageNet)
* Input Size: 128 × 128
* Output: Binary Classification (Real / Fake)
* Optimization: Transfer Learning + Fine-Tuning

---

## 🎯 Results

* Achieved ~80% accuracy on validation dataset
* Balanced performance with efficient inference
* Supports real-time prediction in web interface

---

## 🔍 Explainable AI (Grad-CAM)

The model provides visual explanations by highlighting important regions in the image that influenced the prediction, improving transparency and trust.

---

## 🚀 Future Improvements

* 🔧 Improve model accuracy with larger datasets
* 🌍 Deploy on cloud for public access
* 📊 Add prediction history dashboard
* 🎯 Multi-class manipulation detection
* ⚡ Optimize inference speed further

---

## 👨‍💻 Author

**Harshvardhansinh Vaghela**
AI & Data Science Enthusiast

---

## ⭐ Acknowledgements

* TensorFlow & Keras
* Streamlit
* Open-source datasets from Kaggle

---

## 📌 License

This project is for educational and research purposes.
