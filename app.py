import streamlit as st
import numpy as np
from PIL import Image
import cv2

st.set_page_config(page_title="Face Recognition AI", page_icon="🎭")

st.title("🎭 Real-Time Face Detection System")
st.subheader("Built by Atulya Singh | LPU Punjab")
st.markdown("---")

st.markdown("""
### About This Project
AI-powered face detection system using **Computer Vision** and **Deep Learning.**

**Detects:**
- 👤 Human Faces in any image
- 👁️ Eyes detection
- 📍 Bounding box with coordinates
- 🔢 Total face count in image

**Tech Stack:** Python | OpenCV | Haar Cascade Classifier | Computer Vision | Streamlit
""")

st.markdown("---")
st.subheader("📸 Upload an Image to Detect Faces")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("🤖 AI is detecting faces..."):

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

        faces = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        st.markdown("---")

        if len(faces) == 0:
            st.warning("No faces detected. Please upload a clear face image.")
        else:
            st.subheader(f"✅ {len(faces)} Face(s) Detected!")

            img_result = img_array.copy()

            for i, (x, y, w, h) in enumerate(faces):
                cv2.rectangle(
                    img_result,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0), 3
                )
                cv2.putText(
                    img_result,
                    f"Face {i+1}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2
                )

                face_roi_gray = img_gray[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(face_roi_gray)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(
                        img_result,
                        (x+ex, y+ey),
                        (x+ex+ew, y+ey+eh),
                        (255, 0, 0), 2
                    )

            st.image(
                img_result,
                caption=f"{len(faces)} face(s) detected with eye markers",
                use_column_width=True
            )

            st.markdown("---")
            st.subheader("📊 Detection Details")

            for i, (x, y, w, h) in enumerate(faces):
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric(f"Face {i+1} — X", x)
                with col2:
                    st.metric(f"Face {i+1} — Y", y)
                with col3:
                    st.metric(f"Face {i+1} — Width", w)
                with col4:
                    st.metric(f"Face {i+1} — Height", h)

st.markdown("---")
st.markdown("""
**🔗 GitHub:** github.com/1322atulya/Face-Recognition-ai-ml  
**🎓 Achievement:** Cognizant Technoverse National Finalist | Top 10 in India | LPU Punjab  
**👨‍💻 Developer:** Atulya Singh
""")
