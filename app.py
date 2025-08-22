# app.py
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
import numpy as np
import cv2
import pydicom
from PIL import Image

# --- CONFIGURATION ---
IMG_SIZE = 224
MODEL_PATH = 'best_pneumonia_model.h5'
LAST_CONV_LAYER_NAME = 'conv5_block16_2_conv' # For DenseNet121

# --- MODEL AND GRAD-CAM LOADING ---
st.set_page_config(layout="wide", page_title="Pneumonia Detection from Chest X-Rays")

@st.cache_resource
def load_app_model(model_path):
    """Loads the trained Keras model."""
    return load_model(model_path)

model = load_app_model(MODEL_PATH)

# --- GRAD-CAM FUNCTIONS (Adapted for Streamlit) ---
def get_gradcam_heatmap(img_array, last_conv_layer_name, pred_index=None):
    """Generates the Grad-CAM heatmap."""
    grad_model = Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def generate_and_display_gradcam(img_3c):
    """Prepares image, predicts, and generates Grad-CAM overlay."""
    img_array = np.expand_dims(img_3c, axis=0) / 255.0

    pred = model.predict(img_array)[0][0]
    label = "PNEUMONIA" if pred > 0.5 else "NORMAL"
    confidence = pred if pred > 0.5 else 1 - pred

    heatmap = get_gradcam_heatmap(img_array, LAST_CONV_LAYER_NAME)
    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = heatmap * 0.4 + img_3c
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return label, confidence, superimposed_img

# --- STREAMLIT UI ---
st.title("🩺 AI-Powered Pneumonia Detection")
st.markdown("Upload a chest X-ray (DICOM or standard image format) and the AI will predict whether it shows signs of pneumonia. It will also generate a heatmap to show which areas of the lung it focused on.")

uploaded_file = st.file_uploader("Choose an X-ray image...", type=["dcm", "jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read and process the uploaded image
    if uploaded_file.name.endswith('.dcm'):
        dcm = pydicom.dcmread(uploaded_file)
        img = dcm.pixel_array
    else:
        img = Image.open(uploaded_file)
        img = np.array(img)

    # Convert to a standardized 3-channel 8-bit image
    if len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1): # Grayscale
        img_8u = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        original_img_3c = cv2.cvtColor(img_8u, cv2.COLOR_GRAY2RGB)
    else: # Already color
        if img.shape[2] == 4: # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        original_img_3c = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Resize for model input
    resized_img_3c = cv2.resize(original_img_3c, (IMG_SIZE, IMG_SIZE))

    st.header("Diagnosis Results")
    col1, col2 = st.columns(2)

    with col1:
        st.image(original_img_3c, caption='Original Uploaded X-Ray', use_column_width=True)

    with col2:
        with st.spinner('AI is analyzing the image...'):
            label, confidence, gradcam_img = generate_and_display_gradcam(resized_img_3c)
            st.image(gradcam_img, caption='Grad-CAM: AI Focus Heatmap', use_column_width=True)

    # Display final diagnosis
    if label == "PNEUMONIA":
        st.error(f"**Diagnosis: {label}**")
    else:
        st.success(f"**Diagnosis: {label}**")
    
    st.info(f"**Confidence Score: {confidence:.2%}**")

    st.markdown("""
    **Disclaimer:** This is an experimental AI tool and is **not a substitute for a professional medical diagnosis**. 
    The results should be verified by a qualified radiologist.
    """)
