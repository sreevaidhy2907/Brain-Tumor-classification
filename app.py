# app.py
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Brain Tumor Classification")
st.write("Upload an MRI image to classify the brain tumor type.")

# ======================================
# LOAD MODEL (CACHE FOR SPEED)
# ======================================
@st.cache_resource
def load_efficientnet():
    model = load_model("efficientnet_finetuned.keras")
    return model

model = load_efficientnet()

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]

# ======================================
# IMAGE PREPROCESSING
# ======================================
def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image)

    # Ensure 3 channels
    if image.shape[-1] == 4:
        image = image[:, :, :3]

    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image

# ======================================
# FILE UPLOADER
# ======================================
uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Load image safely
    image = Image.open(uploaded_file).convert("RGB")

    # Display image (Streamlit-safe range)
    st.image(image, caption="Uploaded MRI Image", width=300)

    # Preprocess
    input_tensor = preprocess_image(image)

    # Prediction
    preds = model.predict(input_tensor)
    pred_index = np.argmax(preds)
    confidence = np.max(preds)

    predicted_class = CLASS_NAMES[pred_index]

    # ======================================
    # RESULTS
    # ======================================
    st.markdown("## 🔍 Prediction Result")

    st.success(f"**Prediction:** {predicted_class.upper()}")
    st.info(f"**Confidence:** {confidence * 100:.2f}%")

    # Show probabilities
    st.markdown("### 📊 Class Probabilities")
    for i, class_name in enumerate(CLASS_NAMES):
        st.write(f"{class_name}: {preds[0][i] * 100:.2f}%")

else:
    st.warning("Please upload an MRI image to begin.")