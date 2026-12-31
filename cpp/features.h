// Sound -> small picture (32 time steps x 40 bands). Same maths as mosquito/features.py.
// Plain C++11 without Arduino calls, so the same file runs on the ESP32 and in the Mac tests.
#pragma once
#include <cmath>
#include <cstdint>

namespace mosquito {

constexpr int RATE = 8000, FFT = 512, HOP = 256, FRAMES = 32, BANDS = 40;
constexpr float LOW_HZ = 200, HIGH_HZ = 3900, TINY = 1e-10f;

class Features {
 public:
  Features() {
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < FFT; i++) hann_[i] = float(0.5 - 0.5 * std::cos(2 * pi * i / FFT));
    for (int i = 0; i < FFT / 2; i++) {
      cos_[i] = float(std::cos(2 * pi * i / FFT));
      sin_[i] = float(-std::sin(2 * pi * i / FFT));
    }
    // band edges: evenly spaced on the mel scale
    const double low = mel(LOW_HZ), high = mel(HIGH_HZ);
    for (int b = 0; b < BANDS + 2; b++) {
      const double hz = 700 * (std::pow(10.0, (low + (high - low) * b / (BANDS + 1)) / 2595) - 1);
      edge_[b] = int(std::floor(hz * FFT / RATE + 0.5));
    }
  }

  // FFT samples in -1..1 -> log energy in BANDS bands
  void frame(const float* audio, float* out) {
    for (int i = 0; i < FFT; i++) { re_[i] = audio[i] * hann_[i]; im_[i] = 0; }
    fft();
    for (int b = 0; b < BANDS; b++) {
      const int low = edge_[b], middle = edge_[b + 1], high = edge_[b + 2];
      float sum = 0, weights = 0;
      for (int k = low + 1; k < high; k++) {                      // triangle
        const float w = k <= middle ? float(k - low) / (middle - low) : float(high - k) / (high - middle);
        sum += w * (re_[k] * re_[k] + im_[k] * im_[k]);
        weights += w;
      }
      out[b] = std::log(sum / weights + TINY);
    }
  }

 private:
  static double mel(double hz) { return 2595 * std::log10(1 + hz / 700); }

  // Standard radix-2 FFT, in place.
  void fft() {
    for (int i = 1, j = 0; i < FFT; i++) {                        // put samples in bit-reversed order
      int bit = FFT >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { const float t = re_[i]; re_[i] = re_[j]; re_[j] = t; }
    }
    for (int len = 2; len <= FFT; len <<= 1) {                    // join pairs, then fours, eights ...
      const int half = len / 2, step = FFT / len;
      for (int start = 0; start < FFT; start += len)
        for (int k = 0; k < half; k++) {
          const float c = cos_[k * step], s = sin_[k * step];
          const int a = start + k, b = a + half;
          const float xr = re_[b] * c - im_[b] * s, xi = re_[b] * s + im_[b] * c;
          re_[b] = re_[a] - xr; im_[b] = im_[a] - xi;
          re_[a] += xr;         im_[a] += xi;
        }
    }
  }

  float hann_[FFT], cos_[FFT / 2], sin_[FFT / 2], re_[FFT], im_[FFT];
  int edge_[BANDS + 2];
};

}  // namespace mosquito
