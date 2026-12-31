"""Measure all three detectors on recordings that were never used for training or tuning.

    python scripts/evaluate.py         writes results/metrics.json, docs/img/*.png
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mosquito import baseline, quantize                                        # noqa: E402
from mosquito.data import NOISE_SOURCES, load, manifest, mix, random_window    # noqa: E402
from mosquito.export import load_float, load_int8                              # noqa: E402
from mosquito.features import STEP, WINDOW, all_windows, features              # noqa: E402
from mosquito.metrics import NEEDED_IN_A_ROW, auc, count_alarms, session_interval   # noqa: E402

SETTINGS = json.loads((ROOT / "models" / "thresholds.json").read_text())
FLOAT, INT8 = load_float(), load_int8()
METHODS = {"baseline": "Classic baseline", "network": "Small network", "network_int8": "Small network, 8 bit"}
SNRS = [20, 10, 5, 0, -5, -10]
LONG_ENOUGH = WINDOW + (NEEDED_IN_A_ROW - 1) * STEP      # shorter recordings can never raise an alarm


def score_all(audio, x):
    """Scores of the three detectors for the same windows."""
    b = SETTINGS["baseline"]
    parts = np.array_split(audio, len(audio) // 500 + 1)
    return {"baseline": np.concatenate([baseline.score(a, b["harmonics"], b["fft"])[0] for a in parts]),
            "network": quantize.float_forward(FLOAT, x)[0],
            "network_int8": quantize.score(INT8, x)}


def score_recordings(splits):
    out = []
    for row in manifest(*splits):
        audio = load(row)
        if len(audio) >= WINDOW:
            windows = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::STEP]
            out.append(row | {"length": len(audio), "scores": score_all(windows, all_windows(audio))})
    return out


def check_for_leaks():
    """No session, recording or identical sound may be in two splits."""
    rows, problems = manifest(), 0
    for key in ("session", "recording", "sound"):
        seen = defaultdict(set)
        for row in rows:
            value = hash(load(row).tobytes()) if key == "sound" else row[key]
            seen[value].add(row["split"])
        problems += sum(len(s) > 1 for s in seen.values())
    if problems:
        raise SystemExit(f"{problems} leaks between the splits")
    return "no session, recording name or identical sound is in two splits"


def summary(recordings, method):
    limit = SETTINGS[method]["threshold"]
    positive = lambda r: r["scores"][method] > limit
    mosquito = [r for r in recordings if r["label"]]
    background = [r for r in recordings if not r["label"]]
    by_session = lambda rs: {s: np.concatenate([positive(r) for r in rs if r["session"] == s])
                             for s in {r["session"] for r in rs}}
    hit, false = np.concatenate([positive(r) for r in mosquito]), np.concatenate([positive(r) for r in background])
    recall, fpr = hit.mean(), false.mean()
    hours = sum(r["length"] for r in background) / 8000 / 3600
    alarms = sum(count_alarms(positive(r)) for r in background)
    long = [r for r in mosquito if r["length"] >= LONG_ENOUGH]
    scores = np.concatenate([r["scores"][method] for r in mosquito + background])
    return {
        "mosquito_windows": len(hit), "background_windows": len(false),
        "precision": float(hit.sum() / max(1, hit.sum() + false.sum())),
        "precision_if_balanced": float(recall / max(1e-9, recall + fpr)),
        "recall": float(recall), "recall_95": session_interval(by_session(mosquito)),
        "false_positive_rate": float(fpr), "auc": float(auc(scores, np.r_[np.ones(len(hit)), np.zeros(len(false))])),
        "background_hours": hours, "false_alarms": int(alarms), "false_alarms_per_hour": alarms / hours,
        "recordings_with_alarm": float(np.mean([count_alarms(positive(r)) > 0 for r in long])),
        "recordings_long_enough": len(long),
    }


def per_site(recordings, method):
    limit, out = SETTINGS[method]["threshold"], {}
    for site, label in sorted({(r["site"], r["label"]) for r in recordings}):
        group = [r for r in recordings if (r["site"], r["label"]) == (site, label)]
        hours = sum(r["length"] for r in group) / 8000 / 3600
        entry = {"hours": hours, "windows_positive": float(np.concatenate([r["scores"][method] > limit for r in group]).mean())}
        if not label:
            entry["false_alarms_per_hour"] = sum(count_alarms(r["scores"][method] > limit) for r in group) / hours
        out[f"{site} / {'mosquito' if label else 'background'}"] = entry
    return out


def noise_test(splits=("test", "test_new_site"), count=400):
    """Mix held-out mosquitoes with held-out noise at known levels."""
    rng = np.random.default_rng(3)
    rows = manifest(*splits)
    clips = [a for a in (load(r) for r in rows if r["label"]) if len(a) >= WINDOW]
    sounds = np.stack([random_window(clips[i % len(clips)], rng) for i in range(count)])
    result = {}
    for source in NOISE_SOURCES:
        noises = [a for a in (load(r) for r in rows if r["source"] == source) if len(a) >= WINDOW]
        noise = np.stack([random_window(noises[rng.integers(len(noises))], rng) for _ in range(count)])
        for snr in SNRS:
            mixed = np.stack([mix(s, n, snr) for s, n in zip(sounds, noise)]).astype(np.float32)
            scores = score_all(mixed, features(mixed))
            for method in METHODS:
                result.setdefault(method, {}).setdefault(source, {})[snr] = float(
                    (scores[method] > SETTINGS[method]["threshold"]).mean())
    return result


# ---------- pictures ----------

COLOURS = {"baseline": "#b45309", "network": "#1d4ed8", "network_int8": "#0f766e"}


def draw_spectrograms(path):
    """One real held-out mosquito and one real background from the same place."""
    rows = manifest("test")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, label, title in zip(axes, (1, 0), ("Mosquito", "Background, same place")):
        row = max((r for r in rows if r["site"] == "tanzania_cup" and r["label"] == label),
                  key=lambda r: (min(r["seconds"], 8), r["file"]))
        audio = load(row)[:8 * 8000]
        ax.specgram(audio, NFFT=1024, Fs=8000, noverlap=768, cmap="magma", vmin=-130, vmax=-50)
        ax.set(title=f"{title} (HumBugDB {Path(row['file']).stem})", xlabel="Time (s)", ylim=(0, 3900))
    axes[0].set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def draw_failures(path):
    """The middle recording (by name) of each group that goes wrong, so the examples are not hand-picked."""
    groups = [("oxford_culture", 1, "Missed: phone at a cage, Oxford"),
              ("kenya_culture", 1, "Missed: phone at a cage, Kenya"), ("mimii_fan", 0, "False alarm: unseen fan")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (site, label, title) in zip(axes, groups):
        rows = sorted((r for r in manifest("test", "test_new_site")
                       if (r["site"], r["label"]) == (site, label) and r["seconds"] > 4), key=lambda r: r["file"])
        audio = load(rows[len(rows) // 2])[:8 * 8000]
        ax.specgram(0.1 * audio / np.abs(audio).max(), NFFT=1024, Fs=8000, noverlap=768, cmap="magma", vmin=-130, vmax=-50)
        ax.set(xlabel="Time (s)", ylim=(0, 3900))
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def draw_noise(noise, path):
    names = {"demand": "Rooms and streets", "mimii_fan": "Fan", "librispeech": "Speech"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, source in zip(axes, NOISE_SOURCES):
        for method in ("baseline", "network_int8"):
            ax.plot(SNRS, [100 * noise[method][source][s] for s in SNRS], "o-", color=COLOURS[method], label=METHODS[method])
        ax.set(title=names[source], xlabel="Mosquito louder than noise by (dB)", ylim=(0, 103))
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Windows called mosquito (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    leaks = check_for_leaks()
    print(leaks)
    results = {"leak_check": leaks, "settings": SETTINGS, "sets": {}, "sites": {}}
    for name, splits in {"same sites, new days": ["test"], "new site (Oxford)": ["test_new_site"]}.items():
        recordings = score_recordings(splits)
        results["sets"][name] = {m: summary(recordings, m) for m in METHODS}
        results["sites"] |= {k: {m: per_site(recordings, m)[k] for m in METHODS} for k in per_site(recordings, "baseline")}
        for m in METHODS:
            s = results["sets"][name][m]
            print(f"{name:22} {m:13} recall {s['recall']:.3f} precision {s['precision_if_balanced']:.3f} "
                  f"AUC {s['auc']:.3f} false alarms/h {s['false_alarms_per_hour']:.2f}", flush=True)
    results["noise"] = noise_test()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    draw_spectrograms(ROOT / "docs" / "img" / "spectrogram.png")
    draw_failures(ROOT / "docs" / "img" / "failures.png")
    draw_noise(results["noise"], ROOT / "docs" / "img" / "noise.png")


if __name__ == "__main__":
    main()
