"""Turn the trained network into whole numbers (8 bit), and run it like the ESP32 does.

value = scale * integer. Weights have one scale per output channel, pictures one per layer.
Only integers are used while running, so Python and C++ give exactly the same answer.
"""
import numpy as np

INPUT_SCALE = 8 / 127           # features lie in -8..8
SHIFT = 24                      # a scale factor is stored as whole number / 2^24


def conv(x, weights, bias):
    """3x3 convolution, stride 2, border of one zero. x: (batch, channels, height, width)."""
    x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    view = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))[:, :, ::2, ::2]
    return np.einsum("bchwij,ocij->bohw", view, weights, optimize=True) + bias[:, None, None]


def float_forward(layers, x):
    """The network with normal numbers. Also returns the picture after every layer."""
    x, pictures = x[:, None], []
    for weights, bias in layers[:-1]:
        x = np.maximum(conv(x, weights, bias), 0)
        pictures.append(x)
    weights, bias = layers[-1]
    return x.mean(axis=2).reshape(len(x), -1) @ weights[0] + bias[0], pictures


def quantize(layers, sample):
    """sample: network inputs from the training set, used to find how large each picture gets."""
    _, pictures = float_forward(layers, sample)
    in_scale, result = INPUT_SCALE, {"weights": [], "bias": [], "multiplier": []}
    for (weights, bias), picture in zip(layers[:-1], pictures):
        w_scale = np.abs(weights).max(axis=(1, 2, 3)) / 127
        out_scale = np.percentile(picture, 99.9) / 127
        result["weights"].append(np.round(weights / w_scale[:, None, None, None]).astype(np.int8))
        result["bias"].append(np.round(bias / (w_scale * in_scale)).astype(np.int32))
        result["multiplier"].append(np.round(w_scale * in_scale / out_scale * 2 ** SHIFT).astype(np.int32))
        in_scale = out_scale
    weights, bias = layers[-1]
    w_scale = np.abs(weights).max() / 127
    result["weights"].append(np.round(weights / w_scale).astype(np.int8))
    # the average over 4 time steps is done as a sum, so its scale is a quarter
    result["bias"].append(np.round(bias / (w_scale * in_scale / 4)).astype(np.int32))
    result["output_scale"] = float(w_scale * in_scale / 4)
    return result


def to_int8(x):
    return np.clip(np.floor(x / INPUT_SCALE + 0.5), -127, 127).astype(np.int8)


def int_forward(q, x):
    """x: int8 features (batch, frames, bands) -> whole-number score. Above 0 leans to mosquito."""
    x = x.astype(np.int64)[:, None]
    for weights, bias, multiplier in zip(q["weights"][:-1], q["bias"][:-1], q["multiplier"]):
        total = np.rint(conv(x.astype(float), weights.astype(float), bias.astype(float))).astype(np.int64)
        scaled = (total * multiplier[:, None, None] + 2 ** (SHIFT - 1)) >> SHIFT
        x = np.clip(scaled, 0, 127)                                  # the 0 is also the ReLU
    x = x.sum(axis=2).reshape(len(x), -1)
    return x @ q["weights"][-1][0].astype(np.int64) + int(q["bias"][-1][0])


def score(q, features):
    """Same as the float network's output, but through the 8-bit network."""
    return int_forward(q, to_int8(features)) * q["output_scale"]
