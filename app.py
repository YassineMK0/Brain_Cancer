import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load model
model = load_model('final_model.h5')

# Class labels (same order as training)
class_names = ['brain_glioma', 'brain_menin', 'brain_tumor', 'notumor']

# Streamlit UI
st.title("🧠 Brain MRI Tumor Classification")
st.write("Upload an MRI scan to predict the tumor type.")

uploaded_file = st.file_uploader("Choose an MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded MRI Image', use_column_width=True)

    # Preprocess the image
    img = img.resize((512, 512))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    # Make prediction
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction[0])
    confidence = prediction[0][class_index]

    # Display results
    st.subheader(f"Prediction: `{class_names[class_index]}`")
    st.write(f"Confidence: `{confidence * 100:.2f}%`")
