import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import sys
import os

# Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.gradcam import get_gradcam_heatmap
import cv2

IMG_SIZE = 128

# Load model
model = tf.keras.models.load_model("models/model.keras")

st.set_page_config(page_title="AI Fake Image Detector", page_icon="🧠")

st.title("🧠 AI Image Manipulation Detector")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # 👇 BUTTON HERE
    if st.button("🔍 Analyze Image"):
        
        # if uploaded_file is None:
        #     st.warning("⚠️ Please upload an image first")

        # Preprocess
        img = image.resize((IMG_SIZE, IMG_SIZE))
        img = np.array(img) / 255.0
        img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

        # Predict
        prediction = model.predict(img)[0][0]

        # Result
        confidence = prediction if prediction > 0.5 else 1 - prediction

        if prediction > 0.5:
            st.success("🟢 Real Image Detected")
        else:
            st.error("🔴 Fake Image Detected")

        # Confidence bar
        st.write("### Confidence Score")
        st.progress(float(confidence))
        st.write(f"{confidence*100:.2f}%")

        # Grad-CAM
        st.write("### 🔍 Model Explanation")
        st.write("Highlighted regions show where the model focused to make its decision.")

        heatmap = get_gradcam_heatmap(model, img, "Conv_1")

        heatmap = cv2.resize(heatmap, (image.size[0], image.size[1]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        original = np.array(image)
        superimposed_img = heatmap * 0.4 + original

        st.image(superimposed_img.astype("uint8"), caption="Model Attention")