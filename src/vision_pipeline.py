import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Optional

mp_face_mesh = mp.solutions.face_mesh

# Selected landmark indices for simple heuristics (both eyes region)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]     # approximate contour
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def _euclidean(a, b):
    return np.linalg.norm(a - b)

def eye_aspect_ratio(landmarks_2d: np.ndarray, eye_idx) -> float:
    """
    Simplified Eye Aspect Ratio (EAR) using 6 points.
    """
    p = landmarks_2d[eye_idx, :2]
    # vertical distances
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    # horizontal distance
    h = np.linalg.norm(p[0] - p[3])
    ear = (v1 + v2) / (2.0 * h + 1e-6)
    return float(max(0.0, min(1.0, ear)))

def estimate_yaw_pitch(landmarks_2d: np.ndarray) -> Tuple[float, float]:
    """
    Very coarse yaw/pitch proxy from face mesh centroid vs eyes/nose line.
    Positive yaw: head turned to the right. Positive pitch: looking up.
    This is a heuristic; for production use solvePnP with a 3D model.
    """
    left_eye = landmarks_2d[33, :2]
    right_eye = landmarks_2d[263, :2]
    nose = landmarks_2d[1, :2]  # nose tip approx
    center_line = (left_eye + right_eye) / 2.0
    vec = nose - center_line
    # Normalize by inter-ocular distance to get angle-ish numbers
    iod = np.linalg.norm(right_eye - left_eye) + 1e-6
    yaw = 60.0 * (vec[0] / iod)   # degrees-ish
    pitch = -60.0 * (vec[1] / iod)
    return float(yaw), float(pitch)

class FaceAnalyzer:
    def __init__(self, static_image_mode=False, max_num_faces=5, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mesh = mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def process(self, frame_bgr) -> Dict:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(frame_rgb)
        faces = []
        if res.multi_face_landmarks:
            for fl in res.multi_face_landmarks:
                coords = np.array([(lm.x * w, lm.y * h, lm.z) for lm in fl.landmark], dtype=np.float32)
                left_ear = eye_aspect_ratio(coords, LEFT_EYE_IDX)
                right_ear = eye_aspect_ratio(coords, RIGHT_EYE_IDX)
                yaw, pitch = estimate_yaw_pitch(coords)
                faces.append({
                    "landmarks": coords,
                    "left_ear": left_ear,
                    "right_ear": right_ear,
                    "yaw": yaw,
                    "pitch": pitch
                })
        return {"faces": faces, "size": (w, h)}
