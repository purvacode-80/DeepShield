import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
import os
import tempfile

from models.detector import load_model, predict, predict_video
from models.audio_detector import load_audio_model, predict_audio

# Cache the models so they don't reload on every UI interaction
@st.cache_resource(show_spinner=False)
def get_model_and_device(version="v2"): # Added version to force cache invalidation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = "models/deepfake_weights.pth" if os.path.exists("models/deepfake_weights.pth") else None
    model = load_model(model_path, device)
    return model, device

@st.cache_resource(show_spinner=False)
def get_audio_model(version="v2"): # Added version to force cache invalidation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audio_model = load_audio_model(device=device)
    return audio_model, device

def main():
    st.set_page_config(page_title="DeepShield AI - Deepfake Detector", page_icon="🛡️", layout="centered")
    
    # Advanced CSS Styling
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
        
        * {
            font-family: 'Inter', sans-serif;
        }
        
        /* Modern Glassmorphism Upload Box */
        .stFileUploader {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
        }

        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #1E88E5 0%, #0D47A1 100%);
            color: white;
            padding: 12px 24px;
            font-size: 20px;
            font-weight: 800;
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.2);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(30, 136, 229, 0.5);
            border: 1px solid rgba(255,255,255,0.4);
        }
        
        /* Premium metric cards */
        .metric-card {
            background: rgba(20, 25, 35, 0.8);
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.05);
            padding: 20px;
            text-align: center;
        }

        .footer {
            text-align: center;
            color: #666;
            margin-top: 50px;
            padding-top: 20px;
            font-size: 0.9rem;
            border-top: 1px solid rgba(255,255,255,0.1);
            font-weight: 600;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # 3D Interactive Header using Three.js and Vanta.js
    components.html(
        '''
        <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r134/three.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/vanta@latest/dist/vanta.net.min.js"></script>
        <div id="vanta-bg" style="width: 100%; height: 350px; border-radius: 16px; overflow: hidden; position: relative; border: 1px solid rgba(255,255,255,0.1); box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
            <div style="position: absolute; z-index: 10; width: 100%; height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center; background: radial-gradient(circle, rgba(0,0,0,0.3) 0%, rgba(0,0,0,0.8) 100%); pointer-events: none;">
                <h1 style="color: white; font-family: 'Inter', sans-serif; font-size: 3.5rem; font-weight: 800; margin: 0; text-shadow: 0px 4px 20px rgba(30, 136, 229, 0.8); letter-spacing: -1px;">🛡️ DeepShield AI</h1>
                <p style="color: #a0aec0; font-family: 'Inter', sans-serif; font-size: 1.1rem; font-weight: 500; margin-top: 10px; max-width: 80%; text-align: center;">Advanced Neural Network for Deepfake & Manipulated Media Detection</p>
                <div style="margin-top: 20px; padding: 5px 15px; background: rgba(30, 136, 229, 0.2); border: 1px solid rgba(30, 136, 229, 0.5); border-radius: 20px; color: #64b5f6; font-size: 0.85rem; font-weight: 600; font-family: 'Inter', sans-serif; letter-spacing: 1px;">MODELS ONLINE</div>
            </div>
        </div>
        <script>
        VANTA.NET({
          el: "#vanta-bg",
          mouseControls: true,
          touchControls: true,
          gyroControls: false,
          minHeight: 200.00,
          minWidth: 200.00,
          scale: 1.00,
          scaleMobile: 1.00,
          color: 0x1e88e5,
          backgroundColor: 0x0a0a16,
          points: 12.00,
          maxDistance: 22.00,
          spacing: 18.00
        })
        </script>
        ''',
        height=370,
    )
    
    # Initialize Models
    with st.spinner("Initializing DeepShield Engines (Vision & Audio)..."):
        model, device = get_model_and_device()
        audio_model, _ = get_audio_model()
    
    # 1. Upload Media
    st.markdown("### 📸 Upload Media for Analysis")
    uploaded_file = st.file_uploader("Upload an Image, Video, or Audio file", type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "wav", "mp3", "ogg"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            is_video = file_extension in ['mp4', 'avi', 'mov']
            is_audio = file_extension in ['wav', 'mp3', 'ogg']
            
            # Display uploaded media
            if is_video:
                st.video(uploaded_file)
            elif is_audio:
                st.audio(uploaded_file)
            else:
                image = Image.open(uploaded_file)
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.image(image, caption='Source Media', use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            if st.button("Initiate Scan 🔍"):
                if is_video:
                    with st.spinner("DeepShield is extracting frames and analyzing video stream..."):
                        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}")
                        tfile.write(uploaded_file.read())
                        tfile.close()
                        
                        overall_fake, avg_confidence, frame_results = predict_video(model, tfile.name, device, num_frames=5)
                        os.unlink(tfile.name)
                        
                        st.divider()
                        st.markdown("### 📊 Video Threat Analysis Results")
                        st.progress(int(avg_confidence * 100))
                        
                        if overall_fake:
                            st.error(f"🚨 **THREAT DETECTED: FAKE VIDEO**")
                            st.markdown(f"**Average Confidence Score:** <span style='color:red; font-size:1.5rem; font-weight:bold;'>{avg_confidence:.2%}</span>", unsafe_allow_html=True)
                            st.info("DeepShield has identified synthetic patterns or digital manipulation across multiple frames.")
                        else:
                            st.success(f"✅ **AUTHENTIC: REAL VIDEO**")
                            st.markdown(f"**Average Confidence Score:** <span style='color:green; font-size:1.5rem; font-weight:bold;'>{avg_confidence:.2%}</span>", unsafe_allow_html=True)
                            st.info("DeepShield indicates that the media exhibits authentic characteristics.")
                            
                        st.markdown("#### Frame Breakdown")
                        cols = st.columns(len(frame_results))
                        for idx, res in enumerate(frame_results):
                            with cols[idx]:
                                st.image(res['heatmap'] if res['heatmap'] else res['face_img'], use_container_width=True)
                                result_text = "Fake" if res['is_fake'] else "Real"
                                color = "red" if res['is_fake'] else "green"
                                st.markdown(f"<p style='text-align:center; color:{color}; font-weight:bold;'>{result_text}<br>{res['confidence']:.0%}</p>", unsafe_allow_html=True)

                elif is_audio:
                    with st.spinner("DeepShield is analyzing audio frequencies and spectral features..."):
                        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}")
                        tfile.write(uploaded_file.read())
                        tfile.close()
                        
                        is_fake, confidence = predict_audio(audio_model, tfile.name, device)
                        os.unlink(tfile.name)
                        
                        st.divider()
                        st.markdown("### 📊 Audio Threat Analysis Results")
                        st.progress(int(confidence * 100))
                        
                        if is_fake:
                            st.error(f"🚨 **THREAT DETECTED: AI/SYNTHETIC AUDIO**")
                            st.markdown(f"**Confidence Score:** <span style='color:red; font-size:1.5rem; font-weight:bold;'>{confidence:.2%}</span>", unsafe_allow_html=True)
                            st.info("DeepShield detected anomalies indicative of an AI-generated voice or synthetic modulation.")
                        else:
                            st.success(f"✅ **AUTHENTIC: REAL AUDIO**")
                            st.markdown(f"**Confidence Score:** <span style='color:green; font-size:1.5rem; font-weight:bold;'>{confidence:.2%}</span>", unsafe_allow_html=True)
                            st.info("DeepShield indicates that the audio recording exhibits natural vocal characteristics.")

                else: # It's an image
                    with st.spinner("DeepShield is scanning facial patterns and artifacts..."):
                        is_fake, confidence, processed_face, heatmap_img = predict(model, image, device)
                        
                        st.divider()
                        st.markdown("### 📊 Threat Analysis Results")
                        st.progress(int(confidence * 100))
                        
                        res_col1, res_col2 = st.columns([1.5, 1])
                        
                        with res_col1:
                            if is_fake:
                                st.error(f"🚨 **THREAT DETECTED: FAKE**")
                                st.markdown(f"**Confidence Score:** <span style='color:red; font-size:1.5rem; font-weight:bold;'>{confidence:.2%}</span>", unsafe_allow_html=True)
                                st.info("DeepShield has identified synthetic patterns or digital manipulation in the facial region.")
                            else:
                                st.success(f"✅ **AUTHENTIC: REAL**")
                                st.markdown(f"**Confidence Score:** <span style='color:green; font-size:1.5rem; font-weight:bold;'>{confidence:.2%}</span>", unsafe_allow_html=True)
                                st.info("DeepShield indicates that the media exhibits authentic characteristics.")
                        
                        with res_col2:
                            st.image(heatmap_img, caption="Grad-CAM Suspicious Regions", use_column_width=True)
                        
        except Exception as e:
            st.error(f"Error during analysis: {e}")

    # Footer
    st.markdown('<div class="footer">Developed with ❤️ by <b>Team DeepShield</b></div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
