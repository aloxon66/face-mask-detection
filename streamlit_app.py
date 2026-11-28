import base64
import io

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from detector import annotate

st.set_page_config(page_title="Face Mask Detection", page_icon="😷")
st.title("Face Mask Detection")
st.write("MobileNetV2 transfer learning + OpenCV face detector. "
         "Take a photo with your webcam or upload an image.")

source = st.radio("Input", ["Webcam photo", "Upload image"], horizontal=True)

if source == "Webcam photo":
    file = st.camera_input("Take a photo")
else:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file is not None:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    rgb = np.array(image)
    out, results = annotate(rgb.copy())
    # embed the image directly in the page (no media-file lookup needed)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(out)).save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    st.markdown(
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="max-width:100%;height:auto;border-radius:8px;">',
        unsafe_allow_html=True,
    )
    st.caption("Result")
    if results:
        for r in results:
            st.write(r)
    else:
        st.info("No face detected.")
