"""Sound -> small picture (32 time steps x 40 frequency bands).

cpp/features.h does exactly the same on the ESP32. tests/test_cpp.py compares the two.
"""
import numpy as np

RATE = 8000          # samples per second
FFT = 512            # one spectrum looks at 64 ms of sound
HOP = 256            # a new spectrum every 32 ms
FRAMES = 32          # one decision looks at 32 spectra
BANDS = 40           # frequency bands
WINDOW = FFT + (FRAMES - 1) * HOP        # 8448 samples = 1.056 s
STEP = 16 * HOP                          # a new decision every 0.512 s
LOW_HZ, HIGH_HZ = 200, 3900              # below 200 Hz is mostly hum and rumble
TINY = 1e-10                             # avoids log(0)

HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT) / FFT)).astype(np.float32)


def band_edges():
    """BANDS + 2 FFT bins, evenly spaced on the mel scale (close together at low pitch)."""
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = 700 * (10 ** (np.linspace(mel(LOW_HZ), mel(HIGH_HZ), BANDS + 2) / 2595) - 1)
    return np.round(hz * FFT / RATE).astype(int)


def band_weights():
    """Triangles: band b rises from edge b to edge b+1 and falls to edge b+2. They sum to 1."""
    edges, weights = band_edges(), np.zeros((FFT // 2 + 1, BANDS), np.float32)
    for b in range(BANDS):
        low, middle, high = edges[b:b + 3]
        for k in range(low + 1, high):
            weights[k, b] = (k - low) / (middle - low) if k <= middle else (high - k) / (high - middle)
        weights[:, b] /= weights[:, b].sum()
    return weights


WEIGHTS = band_weights()


def log_bands(audio):
    """audio (..., samples) in -1..1 -> log energy (..., frames, BANDS)."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT, axis=-1)[..., ::HOP, :]
    spectrum = np.fft.rfft(frames * HANN, axis=-1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2) @ WEIGHTS
    return np.log(power + TINY).astype(np.float32)


def normalise(window):
    """Subtract the average, so that only the shape counts and not the loudness."""
    return np.clip(window - window.mean(axis=(-2, -1), keepdims=True), -8, 8)


def features(audio):
    """One or more windows of WINDOW samples -> network input (..., FRAMES, BANDS)."""
    return normalise(log_bands(audio))


def all_windows(audio):
    """Every decision window of a longer recording: (windows, FRAMES, BANDS)."""
    logs = log_bands(audio)
    starts = range(0, len(logs) - FRAMES + 1, STEP // HOP)
    return np.stack([normalise(logs[s:s + FRAMES]) for s in starts])
