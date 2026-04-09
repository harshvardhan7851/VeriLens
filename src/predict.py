import numpy as np
import cv2
import tensorflow as tf

IMG_SIZE = 128

# Load trained model
model = tf.keras.models.load_model("models/model.keras")

def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"❌ Cannot load image. Check path: {image_path}")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))
    return img

def predict(image_path):
    img = preprocess_image(image_path)
    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        return f"Real Image ✅ (Confidence: {prediction:.2f})"
    else:
        return f"Fake Image ❌ (Confidence: {1 - prediction:.2f})"


if __name__ == "__main__":
    path = input("Enter image path: ")
    result = predict(path)
    print(result)