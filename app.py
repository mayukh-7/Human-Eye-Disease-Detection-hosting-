import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Eye Disease Classifier",
    page_icon="👁️",
    layout="centered"
)

# Replace these with the exact alphabetical folder names from your 'train' directory
CLASS_NAMES = [
    "Class 0",
    "Class 1",
    "Class 2",
    "Class 3",
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("Trained_Model.h5", compile=False)

model = load_model()

st.title("👁️ Human Eye Disease Prediction")
st.write("Upload a retinal image to classify it using a fine-tuned **MobileNetV3Large** model.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        # Resize to 224x224; keep pixel range [0, 255] because include_preprocessing=True
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_batch)[0]
        pred_idx = int(np.argmax(preds))
        confidence = float(preds[pred_idx]) * 100

    st.success(f"**Prediction:** {CLASS_NAMES[pred_idx]} ({confidence:.2f}% confidence)")

    st.subheader("Class Probabilities")
    for label, prob in zip(CLASS_NAMES, preds):
        st.write(f"**{label}** — {prob * 100:.2f}%")
        st.progress(float(prob))

st.caption("Prototype for academic demonstration only — not a medical diagnosis.")
