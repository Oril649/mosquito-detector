"""Saves the 8-bit network as a C++ header, and loads saved networks again."""
from pathlib import Path

import numpy as np

from .metrics import NEEDED_IN_A_ROW
from .quantize import SHIFT

MODELS = Path(__file__).resolve().parents[1] / "models"


def write_header(q, threshold, path):
    lines = ["// Made by scripts/train.py. Do not edit by hand.", "#pragma once", "#include <cstdint>", "",
             "namespace mosquito {", "",
             f"constexpr int SHIFT = {SHIFT};",
             f"constexpr int NEEDED_IN_A_ROW = {NEEDED_IN_A_ROW};",
             f"constexpr float THRESHOLD = {threshold:.8e}f;",
             f"constexpr float OUTPUT_SCALE = {q['output_scale']:.8e}f;", ""]

    def array(kind, name, values):
        values = [str(v) for v in np.asarray(values).ravel()]
        lines.append(f"constexpr {kind} {name}[{len(values)}] = {{")
        lines.extend("  " + ", ".join(values[i:i + 20]) + "," for i in range(0, len(values), 20))
        lines.append("};")

    for i, multiplier in enumerate(q["multiplier"], 1):
        array("int8_t", f"CONV{i}_WEIGHTS", q["weights"][i - 1])
        array("int32_t", f"CONV{i}_BIAS", q["bias"][i - 1])
        array("int32_t", f"CONV{i}_MULTIPLIER", multiplier)
    array("int8_t", "OUTPUT_WEIGHTS", q["weights"][-1])
    array("int32_t", "OUTPUT_BIAS", q["bias"][-1])
    lines += ["", "}  // namespace mosquito", ""]
    Path(path).write_text("\n".join(lines))


def load_float():
    d = np.load(MODELS / "wingbeat.npz")
    return [(d[f"w{i}"], d[f"b{i}"]) for i in range(4)]


def load_int8():
    d = np.load(MODELS / "wingbeat_int8.npz")
    return {"weights": [d[f"w{i}"] for i in range(4)], "bias": [d[f"b{i}"] for i in range(4)],
            "multiplier": [d[f"m{i}"] for i in range(3)], "output_scale": float(d["output_scale"])}
