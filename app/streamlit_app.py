import streamlit as st
import cv2
import numpy as np
import sys
import os

# Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.predict import load_model
from utils.processing import process_outputs, draw_masks, get_pollution_level

st.set_page_config(page_title="Microplastic Detection", layout="wide")

st.title("🌊 Microplastic Detection System")
st.markdown("Detect and analyze microplastics using Mask R-CNN")

# Load model
predictor = load_model()

# Upload
uploaded = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    # Prediction
    with st.spinner("🔍 Analyzing image..."):
        outputs = predictor(image)

    masks, classes, counts, total_area = process_outputs(outputs)
    result_image = draw_masks(image, masks)

    # 🖼 Side-by-side images
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="📷 Original Image", channels="BGR")

    with col2:
        st.image(result_image, caption="🧪 Detected Microplastics", channels="BGR")

    # 📊 Metrics
    total_count = sum(counts.values())
    pollution = get_pollution_level(total_count, total_area)

    st.markdown("---")
    st.subheader("📊 Analysis Summary")

    m1, m2, m3 = st.columns(3)

    m1.metric("Total Count", total_count)
    m2.metric("Total Area (px)", int(total_area))
    m3.metric("Pollution Level", pollution)

    # 📌 Detailed counts
    st.markdown("### 🔍 Microplastic Breakdown")
    for label, count in counts.items():
        st.write(f"**{label}** : {count}")
