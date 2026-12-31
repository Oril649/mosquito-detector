import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def tone(pitch, seconds=3.0, noise=0.01, seed=0, overtones=(1, 0.6, 0.4)):
    """A made-up wingbeat: a tone with overtones in soft noise. Only for testing the code."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(8000 * seconds)) / 8000
    wave = sum(a * np.sin(2 * np.pi * pitch * (h + 1) * t + h) for h, a in enumerate(overtones))
    return (0.05 * wave + noise * rng.standard_normal(len(t))).astype(np.float32)


@pytest.fixture
def root():
    return ROOT
