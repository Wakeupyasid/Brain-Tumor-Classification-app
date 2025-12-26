# Importing Libraries
import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
from PIL import Image
from tensorflow import keras
from keras.applications.efficientnet_v2 import preprocess_input


# Settings
Img_size = 224
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]


# Load model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model/classifier_model.keras")
    return model

model = load_model()

# Sidebar
st.sidebar.title("ℹ️ How to Use")
st.sidebar.markdown("""
1. Upload a **brain MRI image**
2. Supported formats: **JPG, PNG, JPEG**
3. The model will predict the **tumor type**
4. Confidence score shows prediction certainty
""")

# UI
st.title("Brain MRI Tumor Classification")
st.write("Upload a brain MRI image and the model will predict the tumor type.")

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "png", "jpeg"]
)

# Prediction
if uploaded_file is not None:

    ## Show image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=300)

    ## Preprocess
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (Img_size, Img_size))
    x = np.expand_dims(img, axis=0)
    x = preprocess_input(x)

    ## Predict
    prediction = model.predict(x)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    ## Result
    st.subheader("Prediction Result")
    st.write(f"**Tumor Type:** {CLASSES[class_index]}")
    st.write(f"**Confidence:** {confidence:.2f}")
    st.info(f"The model is most confident that the MRI corresponds to **{CLASSES[class_index]}**.")
