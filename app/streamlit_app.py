import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
from collections import deque
from src.vision_pipeline import FaceAnalyzer
from src.attention_score import emotion_attentiveness, eyes_open_score, head_pose_score, combine_attention

st.set_page_config(page_title="Attention Detection Dashboard", layout="wide")
st.title("🧠 Facial Expression–Based Attention Detection")

with st.sidebar:
    st.header("Settings")
    VIDEO_SOURCE = st.selectbox("Video source", options=["Webcam (0)", "Sample file path"], index=0)
    file_path = ""
    if VIDEO_SOURCE == "Sample file path":
        file_path = st.text_input("Enter video file path", value="")
    conf_thr = st.slider("Min detection confidence", 0.1, 0.9, 0.5, 0.05)
    tracking_thr = st.slider("Min tracking confidence", 0.1, 0.9, 0.5, 0.05)
    st.caption("Tip: Lower thresholds if faces are not detected consistently.")

placeholder_video = st.empty()
placeholder_metrics = st.empty()
chart_placeholder = st.empty()

run_btn = st.button("Start / Restart")
stop_btn = st.button("Stop")

if 'running' not in st.session_state:
    st.session_state.running = False

if run_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False

if st.session_state.running:
    src = 0 if VIDEO_SOURCE.startswith("Webcam") else file_path
    cap = cv2.VideoCapture(src)
    analyzer = FaceAnalyzer(static_image_mode=False, max_num_faces=5,
                            min_detection_confidence=conf_thr,
                            min_tracking_confidence=tracking_thr)

    history = deque(maxlen=120)  # ~4 seconds at 30fps

    while st.session_state.running and cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            st.warning("Video stream ended or could not read frame.")
            break

        result = analyzer.process(frame)
        faces = result["faces"]
        overlay = frame.copy()

        top_attention = 0.0
        top_emotions = {}

        if faces:
            # Use the largest face (approx) for demo; extend to multi-user later
            h, w = frame.shape[:2]
            # DeepFace works on BGR->RGB internally; pass as is
            try:
                analysis = DeepFace.analyze(overlay, actions=['emotion'], enforce_detection=False, detector_backend='opencv')
                # DeepFace returns list or dict; normalize to dict
                if isinstance(analysis, list) and analysis:
                    analysis = analysis[0]
                emotions = analysis.get('emotion', {})
            except Exception as e:
                emotions = {}

            # Compute metrics for the first face
            f0 = faces[0]
            left_ear, right_ear = f0['left_ear'], f0['right_ear']
            yaw, pitch = f0['yaw'], f0['pitch']

            emo_p = emotion_attentiveness(emotions)
            eyes_p = eyes_open_score(left_ear, right_ear)
            head_p = head_pose_score(yaw, pitch)
            attention = combine_attention(emo_p, eyes_p, head_p)
            top_attention = attention
            top_emotions = emotions

            # Draw simple HUD
            cv2.putText(overlay, f"Attention: {attention:5.1f}%", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 220, 50), 2, cv2.LINE_AA)
            cv2.putText(overlay, f"EAR L/R: {left_ear:.2f}/{right_ear:.2f}", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(overlay, f"Yaw/Pitch: {yaw:+.1f}/{pitch:+.1f}", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(overlay, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 255), 2, cv2.LINE_AA)

        # Display in Streamlit
        placeholder_video.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), channels="RGB")
        history.append(top_attention)
        if len(history) > 1:
            chart_placeholder.line_chart(list(history))

        # Metrics
        with placeholder_metrics.container():
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Current Attention", f"{top_attention:0.1f}%")
            with col2:
                if top_emotions:
                    # show top-3 emotions
                    items = sorted(top_emotions.items(), key=lambda x: x[1], reverse=True)[:3]
                    txt = ", ".join([f"{k}:{v:.1f}%" for k, v in items])
                    st.write(f"Top emotions: {txt}")
                else:
                    st.write("Top emotions: (n/a)")

        # Allow Streamlit to process UI events
        if st.session_state.get("stop_now", False):
            break

    cap.release()
    st.session_state.running = False
else:
    st.info("Click **Start / Restart** to begin. Allow camera permission in your browser.")
