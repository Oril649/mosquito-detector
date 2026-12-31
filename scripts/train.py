"""Train the network, choose thresholds on the validation data, make the 8-bit version.

    python scripts/train.py            about 10 minutes on a free 2-core laptop CPU

Writes models/wingbeat.npz (normal numbers), models/wingbeat_int8.npz, models/thresholds.json
and cpp/model_data.h. The test data is not touched here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mosquito import baseline, quantize                                       # noqa: E402
from mosquito.data import load, manifest, training_set                        # noqa: E402
from mosquito.export import write_header                                      # noqa: E402
from mosquito.features import STEP, WINDOW, all_windows                       # noqa: E402
from mosquito.metrics import auc, threshold_for                               # noqa: E402
from mosquito.net import WingbeatNet, plain_layers                            # noqa: E402

FALSE_POSITIVE_RATE = 0.01      # allowed on validation background, the same for every method


def validation_windows():
    """All validation windows: audio for the baseline, features for the network."""
    audio, x, labels, sources = [], [], [], []
    for row in manifest("val"):
        sound = load(row)
        if len(sound) < WINDOW:
            continue
        # long background files: 60 s is enough
        sound = sound[:60 * 8000]
        windows = np.lib.stride_tricks.sliding_window_view(sound, WINDOW)[::STEP]
        audio.append(windows)
        x.append(all_windows(sound))
        labels += [row["label"]] * len(windows)
        sources += [row["site"]] * len(windows)
    return np.concatenate(audio), np.concatenate(x), np.array(labels), np.array(sources)


def background_by_source(scores, labels, sources):
    return {s: scores[(sources == s) & (labels == 0)] for s in np.unique(sources[labels == 0])}


def train_network(x, y, val_x, val_y, seed, epochs):
    torch.manual_seed(seed)
    model = WingbeatNet()
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    batches = len(x) // 128
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 6e-3, total_steps=epochs * batches)
    x, y, val_x = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(val_x)
    best = (0, None)
    for epoch in range(epochs):
        model.train()
        total = 0
        for batch in torch.randperm(len(x))[:batches * 128].split(128):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[batch].float()), y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            val_auc = auc(torch.cat([model(b) for b in val_x.split(1024)]).numpy(), val_y)
        print(f"  seed {seed} epoch {epoch + 1:2d}: loss {total / batches:.3f}, validation AUC {val_auc:.4f}", flush=True)
        if val_auc > best[0]:
            best = (val_auc, plain_layers(model))
            best = (best[0], [(w.copy(), b.copy()) for w, b in best[1]])
    return best


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--windows", type=int, default=24000)
    options.add_argument("--epochs", type=int, default=12)
    options.add_argument("--seeds", type=int, default=2)
    options = options.parse_args()
    torch.set_num_threads(1)
    start = time.time()

    val_audio, val_x, val_y, val_source = validation_windows()
    print(f"validation: {len(val_y)} windows, {val_y.sum()} with mosquito", flush=True)

    # the baseline gets tuned on the same data as the network
    trials = []
    for fft in (1024, 2048):
        for harmonics in (1, 2, 3, 4):
            scores = np.concatenate([baseline.score(a, harmonics, fft)[0]
                                     for a in np.array_split(val_audio, len(val_audio) // 500 + 1)])
            trials.append((auc(scores, val_y), harmonics, fft, scores))
            print(f"  baseline fft {fft}, {harmonics} harmonics: validation AUC {trials[-1][0]:.4f}", flush=True)
    base_auc, harmonics, fft, base_scores = max(trials, key=lambda t: t[0])
    del val_audio

    x, y = training_set(options.windows)
    print(f"training set: {len(y)} windows after {time.time() - start:.0f} s", flush=True)
    runs = [train_network(x, y, val_x, val_y, seed, options.epochs) for seed in range(options.seeds)]
    net_auc, layers = max(runs, key=lambda r: r[0])

    q = quantize.quantize(layers, x[:2000].astype(np.float32))
    net_scores = quantize.float_forward(layers, val_x)[0]
    int8_scores = quantize.score(q, val_x)
    limit = lambda s: threshold_for(background_by_source(s, val_y, val_source), FALSE_POSITIVE_RATE)
    settings = {
        "baseline": {"harmonics": harmonics, "fft": fft, "threshold": limit(base_scores), "validation_auc": base_auc},
        "network": {"threshold": limit(net_scores), "validation_auc": net_auc,
                    "validation_auc_every_seed": [r[0] for r in runs]},
        "network_int8": {"threshold": limit(int8_scores), "validation_auc": auc(int8_scores, val_y)},
    }
    models = ROOT / "models"
    for name, wb in (("wingbeat", layers), ("wingbeat_int8", list(zip(q["weights"], q["bias"])))):
        arrays = {f"w{i}": w for i, (w, _) in enumerate(wb)} | {f"b{i}": b for i, (_, b) in enumerate(wb)}
        if name.endswith("int8"):
            arrays |= {f"m{i}": m for i, m in enumerate(q["multiplier"])} | {"output_scale": q["output_scale"]}
        np.savez(models / f"{name}.npz", **arrays)
    (models / "thresholds.json").write_text(json.dumps(settings, indent=2) + "\n")
    write_header(q, settings["network_int8"]["threshold"], ROOT / "cpp" / "model_data.h")
    print(json.dumps(settings, indent=2), f"\nfinished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
