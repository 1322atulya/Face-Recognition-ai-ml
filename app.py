import streamlit as st
import numpy as np
from PIL import Image
import cv2
from fer import FER

st.set_page_config(page_title="Face Recognition AI", page_icon="🎭")

st.title("🎭 Real-Time Face Analysis System")
st.subheader("Built by Atulya Singh | LPU Punjab")
st.markdown("---")

st.markdown("""
### About This Project
AI-powered facial analysis system using **Deep Learning** and **Computer Vision.**

**Detects:**
- 😊 Emotion — Happy, Sad, Angry, Surprised, Fear, Disgust, Neutral
- 📍 Face Location — Bounding box coordinates

**Tech Stack:** Python | OpenCV | FER | Deep Learning | Streamlit
""")

st.markdown("---")
st.subheader("📸 Upload a Face Image to Analyze")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("🤖 AI is analyzing the face..."):
        try:
            detector = FER(mtcnn=False)
            results = detector.detect_emotions(img_bgr)

            if results:
                st.markdown("---")
                st.subheader("✅ Analysis Results")

                for i, face in enumerate(results):
                    emotions = face['emotions']
                    dominant = max(emotions, key=emotions.get)
                    score = emotions[dominant]
                    box = face['box']

                    st.markdown(f"**Face {i+1}:**")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("😊 Dominant Emotion", dominant.upper())
                    with col2:
                        st.metric("🎯 Confidence", f"{score*100:.1f}%")

                    st.markdown("**📊 All Emotion Scores:**")
                    for emotion, score in sorted(
                        emotions.items(), 
                        key=lambda x: x[1], 
                        reverse=True
                    ):
                        st.progress(
                            float(score), 
                            text=f"{emotion.capitalize()}: {score*100:.1f}%"
                        )

                    img_copy = img_array.copy()
                    x, y, w, h = box
                    cv2.rectangle(
                        img_copy,
                        (x, y), (x+w, y+h),
                        (0, 255, 0), 3
                    )
                    cv2.putText(
                        img_copy,
                        dominant.upper(),
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2
                    )
                    st.image(
                        img_copy,
                        caption="Face Detected",
                        use_column_width=True
                    )
            else:
                st.warning("No face detected. Please upload a clear face image.")

        except Exception as e:
            st.error(f"Error: {str(e)}")

st.markdown("---")
st.markdown("""
**🔗 GitHub:** github.com/1322atulya/Face-Recognition-ai-ml  
**🎓 Project:** Cognizant Technoverse National Finalist | LPU Punjab  
**👨‍💻 Developer:** Atulya Singh
""")
