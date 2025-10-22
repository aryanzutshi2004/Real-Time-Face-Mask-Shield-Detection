import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
from PIL import Image
import numpy as np

# -----------------------
# 🎯 App Configuration
# -----------------------
st.set_page_config(page_title="Face Mask Detection", layout="wide")
st.title("😷 Real-Time Face Mask Detection using YOLOv8")

# -----------------------
# 🧠 Load Model
# -----------------------
@st.cache_resource
def load_model():
    model = YOLO("../artifacts/best.pt")  # change path if needed
    return model

model = load_model()

st.sidebar.header("⚙️ Settings")
confidence = st.sidebar.slider("Confidence Threshold", 0.25, 1.0, 0.5)

# -----------------------
# 📸 Input Source
# -----------------------
source = st.radio("Choose Input Source:", ["Upload Image", "Use Webcam"])

# -----------------------
# 🖼️ Image Upload Mode
# -----------------------
if source == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Convert to array for YOLO
        results = model.predict(np.array(img), conf=confidence)
        res_plotted = results[0].plot()

        st.image(res_plotted, caption="Detection Result", use_column_width=True)

# -----------------------
# 🎥 Webcam Mode
# -----------------------
elif source == "Use Webcam":
    st.write("Click the button below to start real-time detection.")
    run = st.checkbox("Start Webcam")

    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    while run:
        ret, frame = camera.read()
        if not ret:
            st.error("Failed to access webcam.")
            break

        # Perform detection
        results = model.predict(frame, conf=confidence)
        annotated_frame = results[0].plot()

        # Convert from BGR (OpenCV) to RGB (Streamlit)
        FRAME_WINDOW.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))

    else:
        camera.release()
        st.write("Webcam stopped.")
