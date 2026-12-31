import numpy as np
import pytest
from conftest import tone

from mosquito import baseline
from mosquito.data import loudness, mix
from mosquito.features import BANDS, FRAMES, WEIGHTS, WINDOW, all_windows, band_edges, features
from mosquito.metrics import auc, count_alarms, threshold_for


def test_band_edges_never_repeat():
    assert (np.diff(band_edges()) > 0).all()
    assert np.allclose(WEIGHTS.sum(axis=0), 1)


def test_features_ignore_loudness():
    sound = tone(500)[:WINDOW]
    assert features(sound).shape == (FRAMES, BANDS)
    assert np.allclose(features(sound), features(sound * 0.1), atol=1e-2)


def test_louder_band_is_at_the_tone():
    picture = features(tone(1000, overtones=(1,))[:WINDOW]).mean(axis=0)
    middle_hz = band_edges()[1:-1] * 8000 / 512
    assert abs(middle_hz[picture.argmax()] - 1000) < 60


def test_all_windows_matches_single_windows():
    sound = tone(450)
    assert np.allclose(all_windows(sound)[2], features(sound[2 * 4096:2 * 4096 + WINDOW]), atol=1e-5)


@pytest.mark.parametrize("pitch", [350, 500, 700, 850])
def test_baseline_finds_the_pitch(pitch):
    score, found = baseline.score(tone(pitch)[:WINDOW])
    noise_score, _ = baseline.score(np.random.default_rng(1).standard_normal(WINDOW) * 0.01)
    assert abs(found[0] - pitch) < 10
    assert score[0] > noise_score[0] + 5


def test_mix_has_the_requested_level():
    rng = np.random.default_rng(0)
    sound, noise = tone(500)[:WINDOW], rng.standard_normal(WINDOW) * 0.001
    added = mix(sound, noise, 6) - sound
    assert 20 * np.log10(loudness(sound) / loudness(added)) == pytest.approx(6, abs=0.1)


def test_auc():
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert auc([1, 2, 3, 4], [0, 1, 0, 1]) == 0.75


def test_threshold_keeps_false_positives_low():
    limit = threshold_for({"a": np.arange(100.0), "b": np.arange(100.0)}, 0.05)
    assert (np.arange(100.0) > limit).mean() == pytest.approx(0.05)


def test_alarm_needs_three_in_a_row_and_counts_once():
    assert count_alarms([1, 1, 0, 1, 1]) == 0
    assert count_alarms([1, 1, 1, 1, 1, 1]) == 1
    assert count_alarms([1, 1, 1, 0, 1, 1, 1]) == 2
