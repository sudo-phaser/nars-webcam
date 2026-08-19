import streamlit as st
from ultralytics import YOLO
import cv2

st.set_page_config(page_title="NARS Webcam", layout="centered")
st.title("👘 NARS: Live Nigerian Attire Detection")
st.write("Point your camera at Gele, Agbada, Isiagu, etc. Press 'Stop' to end.")

# Load model once
@st.cache_resource
def load_model():
    return YOLO('best.pt')

model = load_model()

# Tribe names - must match your data.yaml order
class_names = [
    'agbada', 'anger_fabric', 'apa_fabric', 'babanriga', 'bowler_hat',
    'ede_kpasa', 'eko_kpara', 'etibo', 'fila', 'gele', 'hula',
    'isiagu', 'ivie', 'mudukare', 'noppiiire', 'okpu_agu',
    'okpu_ododo', 'okuku', 'onyo', 'rawani', 'top_hat', 'usobo'
]

run = st.toggle('Start Camera') # toggle button looks cleaner
FRAME_WINDOW = st.image([])

if run:
    cap = cv2.VideoCapture(0) # 0 = default webcam. Try 1 if it doesn't work

    if not cap.isOpened():
        st.error("Webcam not found. Check if another app is using it.")
        st.stop()

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to grab frame")
            break

        # Run YOLO. device='cpu' for Streamlit Cloud
        results = model(frame, conf=0.60, verbose=False, device='cpu')[0]

        # Draw boxes
        annotated_frame = results.plot()
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        FRAME_WINDOW.image(annotated_frame)

        # Check if user stopped
        if not run:
            break

    cap.release()
else:
    st.info("Click 'Start Camera' to begin detection")