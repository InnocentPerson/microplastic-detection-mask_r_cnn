import streamlit as st
import cv2
import numpy as np
import sys
import os
import pandas as pd

# Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.predict import load_model
from utils.processing import process_outputs, draw_masks, get_pollution_level, draw_labels

st.set_page_config(page_title="Microplastic Detection", layout="wide")

st.title("🌊 Microplastic Detection System")
st.markdown("Detect and analyze microplastics using Mask R-CNN")

# -------------------------------
# Sidebar Controls
# -------------------------------
st.sidebar.header("⚙️ Controls")

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold", 0.0, 1.0, 0.5, 0.05
)

show_masks = st.sidebar.checkbox("Show Segmentation Masks", True)
show_labels = st.sidebar.checkbox("Show Labels", True)

# -------------------------------
# Load model
# -------------------------------
@st.cache_resource
def get_model():
    return load_model()

predictor = get_model()

# -------------------------------
# MULTIPLE FILE UPLOAD
# -------------------------------
uploaded_files = st.file_uploader(
    "📤 Upload Multiple Images", 
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True
)

# -------------------------------
# SUBMIT BUTTON
# -------------------------------
if uploaded_files and st.button("🚀 Run Detection on All Images"):

    overall_counts = {}
    total_images = len(uploaded_files)

    st.success(f"Processing {total_images} images...")

    for idx, uploaded in enumerate(uploaded_files):

        st.markdown(f"---")
        st.subheader(f"📸 Image {idx+1}")

        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        with st.spinner("Analyzing..."):
            outputs = predictor(image)

        masks, classes, counts, total_area = process_outputs(
            outputs, threshold=confidence_threshold
        )

        # Draw masks
        if show_masks:
            result_image = draw_masks(image, masks, classes)
        else:
            result_image = image.copy()

        # Draw labels
        if show_labels:
            result_image = draw_labels(result_image, masks, classes)

        # Display images
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original", channels="BGR")

        with col2:
            st.image(result_image, caption="Detected", channels="BGR")

        # Metrics
        total_count = sum(counts.values())
        pollution = get_pollution_level(total_count, total_area)

        st.write(f"**Total Count:** {total_count}")
        st.write(f"**Pollution Level:** {pollution}")

        # Update overall counts
        for k, v in counts.items():
            overall_counts[k] = overall_counts.get(k, 0) + v

    # -------------------------------
    # FINAL SUMMARY (ALL IMAGES)
    # -------------------------------
    st.markdown("## 📊 Overall Summary")

    if overall_counts:
        df = pd.DataFrame({
            "Type": list(overall_counts.keys()),
            "Count": list(overall_counts.values())
        })

        st.bar_chart(df.set_index("Type"))

        for k, v in overall_counts.items():
            st.write(f"**{k}** : {v}")
    else:
        st.warning("No microplastics detected across images")