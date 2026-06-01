import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
from datetime import datetime

st.set_page_config(
    page_title="Multi-Crop Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.markdown("""
<style>
.title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #1B5E20;
}
.card {
    background: #F1F8E9;
    color: #111;
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    text-align: center;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<div class='title'>🌿 Multi-Crop Plant Disease Detection System</div>",
    unsafe_allow_html=True
)

st.write("### CNN-based plant disease detection for multiple crops using TensorFlow and Streamlit")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.keras")

@st.cache_data
def load_classes():
    with open("class_names.json", "r") as f:
        return json.load(f)

model = load_model()
class_names = load_classes()

def clean_label(label):
    return label.replace("___", " - ").replace("_", " ")

def get_treatment(label):
    label = label.lower()

    if "healthy" in label:
        return "The plant appears healthy. Continue regular watering, sunlight, and monitoring."

    if "blight" in label:
        return "Remove infected leaves, avoid overhead watering, improve air circulation, and apply copper-based fungicide or Mancozeb."

    if "rust" in label:
        return "Use resistant varieties if available, remove infected leaves, and apply a recommended fungicide."

    if "powdery_mildew" in label or "mildew" in label:
        return "Improve air circulation, avoid excess moisture, and apply sulfur-based or recommended fungicide."

    if "black_rot" in label or "rot" in label:
        return "Remove infected plant parts, avoid waterlogging, improve drainage, and apply suitable fungicide."

    if "leaf_spot" in label or "spot" in label:
        return "Remove affected leaves, keep foliage dry, avoid overhead watering, and apply suitable fungicide."

    if "scab" in label:
        return "Remove infected leaves/fruits and apply recommended fungicide during early infection stages."

    if "virus" in label or "mosaic" in label:
        return "Remove infected plants, control insect vectors, and avoid using infected seeds or tools."

    if "bacterial" in label:
        return "Remove infected leaves, avoid overhead irrigation, sanitize tools, and use copper-based bactericide if recommended."

    return "Disease detected. Please consult a local agriculture expert for crop-specific treatment."

uploaded_file = st.file_uploader(
    "Upload a crop leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    img = image.resize((128, 128))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    index = np.argmax(prediction[0])
    confidence = prediction[0][index] * 100
    predicted_label = class_names[index]

    readable_label = clean_label(predicted_label)
    treatment = get_treatment(predicted_label)

    with col2:
        st.subheader("🔍 Prediction Result")

        st.markdown(
            f"<div class='card'><h3>Detected Disease</h3><h2>{readable_label}</h2></div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<div class='card'><h3>Confidence</h3><h2>{confidence:.2f}%</h2></div>",
            unsafe_allow_html=True
        )

        st.subheader("💊 Treatment Recommendation")
        st.info(treatment)

    report = f"""
MULTI-CROP PLANT DISEASE DETECTION REPORT

Generated On: {datetime.now().strftime("%d-%m-%Y %H:%M")}

Prediction:
{readable_label}

Confidence:
{confidence:.2f}%

Treatment Recommendation:
{treatment}

Technology Used:
Python, Streamlit, TensorFlow, CNN, PlantVillage Dataset
"""

    st.download_button(
        "📄 Download Report",
        report,
        file_name="plant_disease_report.txt",
        mime="text/plain"
    )

else:
    st.info("Upload a leaf image to detect crop disease.")