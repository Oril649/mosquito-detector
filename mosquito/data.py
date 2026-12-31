"""Reads the clips and makes training examples."""
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from .features import BANDS, HIGH_HZ, LOW_HZ, RATE, WINDOW, log_bands, normalise

ROOT = Path(__file__).resolve().parents[1]
NOISE_SOURCES = ("demand", "mimii_fan", "librispeech")


def manifest(*splits):
    with open(ROOT / "data" / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not splits or r["split"] in splits]
    for r in rows:
        r["label"], r["seconds"] = int(r["label"]), float(r["seconds"])
    return rows


def load(row):
    return sf.read(ROOT / "data" / "clips" / row["file"], dtype="float32")[0]


def loudness(audio):
    """Average level between 200 and 3900 Hz, the range the detector listens to."""
    spectrum = np.abs(np.fft.rfft(audio, axis=-1)) ** 2
    hz = np.fft.rfftfreq(audio.shape[-1], 1 / RATE)
    return np.sqrt(spectrum[..., (hz > LOW_HZ) & (hz < HIGH_HZ)].mean(axis=-1)) + 1e-9


def mix(sound, noise, snr_db):
    """Add noise so that sound is snr_db louder than it. 0 dB means equally loud."""
    gain = loudness(sound) / loudness(noise) * 10 ** (-snr_db / 20)
    mixed = sound + gain * noise
    return mixed / max(1.0, np.abs(mixed).max())


def random_window(audio, rng):
    start = rng.integers(0, len(audio) - WINDOW + 1)
    return audio[start:start + WINDOW]


class Pool:
    """Picks a site first, then a session, then a clip, so that big sites don't dominate."""

    def __init__(self, rows):
        self.tree = {}
        for row in rows:
            audio = load(row)
            if len(audio) >= WINDOW:
                self.tree.setdefault(row["site"], {}).setdefault(row["session"], []).append(audio)

    def window(self, rng):
        level = self.tree
        for _ in range(2):
            level = level[list(level)[rng.integers(len(level))]]
        return random_window(level[rng.integers(len(level))], rng)


def random_microphone(rng):
    """A smooth random change over the 40 bands (about +-6 dB), like another microphone.

    Without it the network learns to recognise the phone of a site instead of the mosquito.
    """
    band = np.linspace(0, np.pi, BANDS)
    return sum(rng.normal(0, 0.8) * np.cos(k * band) for k in (1, 2, 3)).astype(np.float32)


def training_set(count, seed=0):
    """count windows, half with a mosquito. Both halves get the same places and extra noise."""
    rng = np.random.default_rng(seed)
    rows = manifest("train")
    mosquito = Pool([r for r in rows if r["label"] == 1])
    quiet = Pool([r for r in rows if r["label"] == 0 and r["source"] == "humbugdb"])
    noise = Pool([r for r in rows if r["source"] in NOISE_SOURCES])
    x, y = [], []
    for i in range(count):
        label = i % 2
        if label:
            audio = mosquito.window(rng)
        else:
            audio = (quiet if rng.random() < 0.7 else noise).window(rng)
        if rng.random() < 0.5:       # often background from another place, so the place is no clue
            audio = mix(audio, (quiet if rng.random() < 0.5 else noise).window(rng), rng.uniform(-5, 20))
        x.append(normalise(log_bands(audio) + random_microphone(rng)).astype(np.float16))
        y.append(label)
    return np.stack(x), np.array(y, np.float32)
