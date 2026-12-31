"""Classic detector without machine learning: look for a tone with overtones.

A wingbeat is a tone of roughly 300-900 Hz, and its overtones lie at 2x, 3x, ... that pitch.
Score of a pitch = how far (in dB) the tone and its overtones stand out of the noise near them.
"""
import numpy as np
from scipy.ndimage import median_filter

from .features import RATE

PITCHES = np.arange(280, 920, 4)         # possible wingbeats in Hz
CAP_DB = 20                              # one very loud tone alone must not be enough


def score(audio, harmonics=3, fft=1024):
    """audio (samples,) or (windows, samples) -> (best score in dB, its pitch in Hz)."""
    audio = np.atleast_2d(audio)
    frames = np.lib.stride_tricks.sliding_window_view(audio, fft, axis=-1)[:, ::fft // 2]
    power = (np.abs(np.fft.rfft(frames * np.hanning(fft), axis=-1)) ** 2).mean(axis=1)
    level = 10 * np.log10(power + 1e-10)
    width = 2 * int(150 * fft / RATE) + 1                        # noise = median of +-150 Hz
    stands_out = np.clip(level - median_filter(level, size=(1, width)), 0, CAP_DB)
    total = 0
    for h in range(1, harmonics + 1):
        total = total + stands_out[:, np.round(h * PITCHES * fft / RATE).astype(int)]
    best = total.argmax(axis=1)
    return total[np.arange(len(total)), best] / harmonics, PITCHES[best]
