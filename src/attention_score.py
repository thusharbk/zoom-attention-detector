from typing import Dict, Tuple
import numpy as np

ATTENTIVE_EMOTIONS = {"neutral", "happy", "surprise"}
INATTENTIVE_EMOTIONS = {"sad", "angry", "fear", "disgust"}

def emotion_attentiveness(emotions: Dict[str, float]) -> float:
    """Returns 0..1 attentive probability from emotion softmax dict."""
    p_att = sum(emotions.get(k, 0.0) for k in ATTENTIVE_EMOTIONS)
    p_inatt = sum(emotions.get(k, 0.0) for k in INATTENTIVE_EMOTIONS)
    total = p_att + p_inatt + 1e-6
    return float(np.clip(p_att / total, 0.0, 1.0))

def eyes_open_score(left_ear: float, right_ear: float) -> float:
    """Heuristic: EAR > ~0.22 indicates open eyes on many webcams."""
    ear = 0.5 * (left_ear + right_ear)
    # Map [0.12 .. 0.30+] to [0 .. 1]
    return float(np.clip((ear - 0.12) / (0.30 - 0.12), 0.0, 1.0))

def head_pose_score(yaw_deg: float, pitch_deg: float) -> float:
    """Penalize large head turns or looking down/up too much."""
    yaw_penalty = np.clip(abs(yaw_deg) / 40.0, 0.0, 1.0)  # >40° => 0
    pitch_penalty = np.clip(abs(pitch_deg) / 30.0, 0.0, 1.0)  # >30° => 0
    return float(np.clip(1.0 - 0.5 * (yaw_penalty + pitch_penalty), 0.0, 1.0))

def combine_attention(emotion_p: float, eyes_p: float, head_p: float) -> float:
    """Weighted mix to 0..100."""
    w_emotion, w_eyes, w_head = 0.6, 0.25, 0.15
    score = 100.0 * (w_emotion * emotion_p + w_eyes * eyes_p + w_head * head_p)
    return float(np.clip(score, 0.0, 100.0))
