"""Compiles the ESP32 code for this computer and compares it with Python on the same sound."""
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from conftest import ROOT, tone

from mosquito.export import write_header
from mosquito.features import WINDOW, all_windows, log_bands
from mosquito.quantize import float_forward, int_forward, quantize, to_int8

THRESHOLD = 0.0


def random_layers():
    """A network with random weights: enough to check the maths, no training needed."""
    rng = np.random.default_rng(5)
    shapes = [(8, 1, 3, 3), (16, 8, 3, 3), (24, 16, 3, 3), (1, 120)]
    return [(rng.normal(0, 1 / np.sqrt(np.prod(s[1:])), s), rng.normal(0, 0.1, s[0])) for s in shapes]


@pytest.fixture(scope="module")
def sound(tmp_path_factory):
    path = tmp_path_factory.mktemp("sound") / "tone.wav"
    sf.write(path, np.concatenate([tone(480), tone(700, noise=0.03, seed=1), tone(500, overtones=())]), 8000, "PCM_16")
    return path, sf.read(path, dtype="float32")[0]


@pytest.fixture(scope="module")
def built(tmp_path_factory, sound):
    folder = tmp_path_factory.mktemp("cpp")
    for f in ("features.h", "network.h", "detector.h", "host.cpp"):
        shutil.copy(ROOT / "cpp" / f, folder)
    q = quantize(random_layers(), all_windows(sound[1]))
    write_header(q, THRESHOLD, folder / "model_data.h")
    subprocess.run(["c++", "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "host.cpp", "-o", "host"], cwd=folder, check=True)
    return folder / "host", q


def run(program, *args, **kwargs):
    text = subprocess.run([program, *map(str, args)], check=True, capture_output=True, **kwargs).stdout
    return np.array([[float(v) for v in line.split()] for line in text.decode().splitlines()])


def test_spectra_match(built, sound):
    ours = run(built[0], "logs", sound[0])
    python = log_bands(sound[1])
    assert ours.shape == python.shape
    assert np.abs(ours - python).max() < 2e-3


def test_network_is_identical_on_the_same_input(built, sound):
    result = run(built[0], "scores", sound[0])
    inputs = result[:, 2:].reshape(-1, 32, 40).astype(np.int8)
    expected = int_forward(built[1], inputs) * built[1]["output_scale"]
    assert np.allclose(result[:, 0], expected, rtol=1e-5, atol=1e-6)


def test_whole_chain_matches(built, sound):
    result = run(built[0], "scores", sound[0])
    python = to_int8(all_windows(sound[1]))
    assert len(result) == len(python) == (len(sound[1]) - WINDOW) // 4096 + 1
    assert np.abs(result[:, 2:].reshape(python.shape) - python).max() <= 1       # rounding only
    positive = result[:, 0] > THRESHOLD
    expected = [i >= 2 and positive[i - 2:i + 1].all() for i in range(len(positive))]
    assert (result[:, 1].astype(bool) == expected).all()


def test_8_bit_is_close_to_normal_numbers(built, sound):
    x = all_windows(sound[1])
    exact = float_forward(random_layers(), x)[0]
    small = int_forward(built[1], to_int8(x)) * built[1]["output_scale"]
    assert np.abs(exact - small).max() < 0.1 * (np.abs(exact).max() + 1e-9)


@pytest.mark.parametrize("hz, low, high", [(500, 0.95, 1.05), (2000, 0.95, 1.05), (7500, 0, 0.01)])
def test_24_to_8_khz_filter(built, hz, low, high):
    """Low tones pass. 7500 Hz must vanish, or it would be heard as a false 500 Hz tone."""
    wave = np.sin(2 * np.pi * hz * np.arange(24000) / 24000).astype(np.float32)
    out = run(built[0], "decimate", input=wave.tobytes())[100:, 0]
    assert low <= np.sqrt(2 * np.mean(out ** 2)) <= high
