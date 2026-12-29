"""Turns tracked points into numbers the classifier can learn from.

Per frame we keep 27 points per side of the body:
  21 points on each hand + 6 arm points (shoulders, elbows, wrists).
Hand shapes are measured relative to the wrist (so it works anywhere in
the frame), and hand/arm positions relative to the shoulders (so it works
whether you sit close to or far from the camera).
"""
import numpy as np

from config import SEQ_LEN

HAND_POINTS = 21
ARM_POINTS = 6
# per hand: 21 shape points (x, y) + wrist position (x, y); arms: 6 (x, y); 2 presence flags
FRAME_DIM = 2 * (HAND_POINTS * 2 + 2) + ARM_POINTS * 2 + 2


def frame_vector(right, left, arms):
    """right/left: 21 (x, y) pairs or None. arms: 6 (x, y) pairs or None."""
    if arms is not None:
        a = np.asarray(arms, dtype=np.float32)
        center = (a[0] + a[1]) / 2.0
        scale = float(np.linalg.norm(a[0] - a[1])) or 0.3
        arm_part = ((a - center) / scale).flatten()
    else:
        center = np.array([0.5, 0.5], dtype=np.float32)
        scale = 0.3
        arm_part = np.zeros(ARM_POINTS * 2, dtype=np.float32)

    parts, present = [], []
    for hand in (right, left):
        if hand is None:
            parts.append(np.zeros(HAND_POINTS * 2 + 2, dtype=np.float32))
            present.append(0.0)
            continue
        h = np.asarray(hand, dtype=np.float32)
        wrist = h[0]
        size = float(np.linalg.norm(h[9] - h[0])) or 1e-3   # wrist to middle-finger knuckle
        shape = ((h - wrist) / size).flatten()
        position = (wrist - center) / scale
        parts.append(np.concatenate([shape, position]))
        present.append(1.0)

    return np.concatenate(parts + [arm_part, np.array(present, dtype=np.float32)]).astype(np.float32)


def resample(frames, length=SEQ_LEN):
    """Stretch or squeeze a (T, FRAME_DIM) sequence to `length` frames."""
    frames = np.asarray(frames, dtype=np.float32)
    if len(frames) == 0:
        return np.zeros((length, FRAME_DIM), dtype=np.float32)
    if len(frames) == 1:
        return np.repeat(frames, length, axis=0)
    src = np.linspace(0, 1, len(frames))
    dst = np.linspace(0, 1, length)
    out = np.empty((length, frames.shape[1]), dtype=np.float32)
    for j in range(frames.shape[1]):
        out[:, j] = np.interp(dst, src, frames[:, j])
    return out


def sequence_vector(frames):
    """One fixed-size vector per take: the resampled frames plus how much each value moved."""
    seq = resample(frames)
    motion = seq.std(axis=0)
    return np.concatenate([seq.flatten(), motion]).astype(np.float32)
