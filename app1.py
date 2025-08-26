import cv2
import time
import platform
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
from deepface import DeepFace

st.set_page_config(page_title="Distraction Alert System", page_icon="🎯", layout="centered")

st.title("🎯 Distraction Alert System for Online Meeting")
st.markdown("Real-time monitoring of attentiveness + emotion using face detection.")

# Cross-platform alert sound
def play_alert():
    if platform.system() == "Windows":
        import winsound
        for _ in range(5):  # exactly 5 beeps
            winsound.Beep(1000, 500)
            time.sleep(0.3)
    else:
        for _ in range(2):
            print("\a")  # simple beep
            time.sleep(0.3)

# Video processor class
class VideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.distraction_start = None
        self.ALERT_THRESHOLD = 3  # seconds without face
        self.alert_triggered = False

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        distraction = len(faces) == 0

        # Draw rectangles if face is found
        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Distraction logic with timer
        if distraction:
            if self.distraction_start is None:
                self.distraction_start = time.time()
                self.alert_triggered = False

            # If still distracted after threshold
            if (time.time() - self.distraction_start > self.ALERT_THRESHOLD):
                cv2.putText(img, "⚠️ DISTRACTED!", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Beep only once per distraction event
                if not self.alert_triggered:
                    play_alert()
                    self.alert_triggered = True

        else:
            self.distraction_start = None
            self.alert_triggered = False

            # ---- Emotion Detection ----
            for (x, y, w, h) in faces:
                face_roi = img[y:y+h, x:x+w]
                try:
                    result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                    emotions = result[0]['emotion']  # dict of all emotions
                    dominant_emotion = result[0]['dominant_emotion']

                    # Show dominant emotion at top
                    cv2.putText(img, f"✅ Attentive + {dominant_emotion.upper()}", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                    # Show all emotions with confidence (above the face)
                    y_offset = y - 10
                    for emotion, score in emotions.items():
                        text = f"{emotion}: {score:.1f}%"
                        cv2.putText(img, text, (x, y_offset),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        y_offset -= 15

                except Exception:
                    cv2.putText(img, "✅ Attentive", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return img

# Stream webcam
webrtc_streamer(
    key="distraction-detection",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={"video": True, "audio": False},
)
