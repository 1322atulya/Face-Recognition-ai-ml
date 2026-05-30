import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image

st.set_page_config(page_title="Face Recognition AI", page_icon="🎭")

st.title("🎭 Real-Time Face Recognition System")
st.subheader("Built by Atulya Singh | LPU Punjab")
st.markdown("---")

st.markdown("""
### About This Project
This AI-powered system uses **Deep Learning** to analyze faces in real-time.
It detects:
- 😊 **Emotion** — Happy, Sad, Angry, Surprised etc.
- 👤 **Age** — Estimated age of the person
- ⚧ **Gender** — Male or Female
- 🌍 **Ethnicity** — Demographic analysis

**Tech Stack:** Python | TensorFlow | DeepFace | OpenCV | Streamlit
""")

st.markdown("---")
st.subheader("📸 Upload a Face Image to Analyze")

uploaded_file = st.file_uploader(
    "Choose an image...", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with st.spinner("🤖 AI is analyzing the face..."):
        try:
            result = DeepFace.analyze(
                img_array,
                actions=['emotion', 'age', 'gender', 'race'],
                enforce_detection=False
            )
            
            st.markdown("---")
            st.subheader("✅ Analysis Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("😊 Dominant Emotion", 
                         result[0]['dominant_emotion'].upper())
                st.metric("👤 Estimated Age", 
                         f"{result[0]['age']} years")
            
            with col2:
                st.metric("⚧ Gender", 
                         result[0]['dominant_gender'].upper())
                st.metric("🌍 Ethnicity", 
                         result[0]['dominant_race'].upper())
            
            st.markdown("---")
            st.subheader("📊 Emotion Probability Breakdown")
            emotions = result[0]['emotion']
            for emotion, score in emotions.items():
                st.progress(int(score), text=f"{emotion}: {score:.1f}%")
                
        except Exception as e:
            st.error("No face detected. Please upload a clear face image.")

st.markdown("---")
st.markdown("""
**🔗 GitHub:** github.com/1322atulya/face-recognition-ai-ml  
**🎓 Project:** Cognizant Technoverse National Finalist | LPU Punjab
""")