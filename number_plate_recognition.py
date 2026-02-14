import streamlit as st
import cv2
import numpy as np
import easyocr
from PIL import Image

# 1. SETUP & PAGE CONFIG
st.set_page_config(page_title="AI Number Plate Recognition", layout="centered")
st.title("🚗 AI License Plate Recognition")
st.write("Detect and extract text from vehicle plates using **Computer Vision** and **OCR**.")

# Initialize the OCR reader (Deep Learning based)
reader = easyocr.Reader(['en'])

# 2. FILE UPLOADER
uploaded_file = st.file_uploader("Choose a car image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Number Plate"):
        with st.spinner("Analyzing image..."):
            # 3. OBJECT DETECTION & OCR
            results = reader.readtext(img_cv)
            
            if results:
                st.subheader("Detected Plates:")
                for (bbox, text, prob) in results:
                    # Filter for typical plate formats (uppercase/numbers)
                    if len(text) > 4: 
                        st.success(f"**Plate Found:** {text.upper()} (Confidence: {prob*100:.2f}%)")
                        
                        # Draw bounding box for visualization
                        top_left = tuple(map(int, bbox[0]))
                        bottom_right = tuple(map(int, bbox[2]))
                        cv2.rectangle(img_cv, top_left, bottom_right, (0, 255, 0), 5)
                
                # Show the processed image
                st.image(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB), caption="Processed Image", use_container_width=True)
            else:
                st.error("No text detected. Please try a clearer image of a license plate.")

st.divider()
st.caption("Final Year Project: Computer Vision & Optical Character Recognition")