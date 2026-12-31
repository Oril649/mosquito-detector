// Listens to a stream of sound: features -> network -> alarm.
#pragma once
#include "features.h"
#include "network.h"

namespace mosquito {

// Three samples at 24 kHz -> one at 8 kHz. A low-pass filter first removes everything above
// 4 kHz; without it, high sounds would fold down and look like low ones (aliasing).
class Decimator {
 public:
  Decimator() {
    float sum = 0;
    for (int i = 0; i < TAPS; i++) {
      const float t = i - (TAPS - 1) / 2.0f, pi = 3.14159265f;
      const float cut = 3700.0f / 24000.0f;
      const float sinc = t == 0 ? 2 * cut : std::sin(2 * pi * cut * t) / (pi * t);
      filter_[i] = sinc * (0.54f - 0.46f * std::cos(2 * pi * i / (TAPS - 1)));
      sum += filter_[i];
    }
    for (int i = 0; i < TAPS; i++) { filter_[i] /= sum; past_[i] = 0; }
  }

  // Returns true when out holds a new 8 kHz sample.
  bool add(float in, float& out) {
    past_[at_] = in;
    at_ = (at_ + 1) % TAPS;
    if (++count_ < 3) return false;
    count_ = 0;
    out = 0;
    for (int i = 0; i < TAPS; i++) out += filter_[i] * past_[(at_ + i) % TAPS];
    return true;
  }

 private:
  static constexpr int TAPS = 63;
  float filter_[TAPS], past_[TAPS];
  int at_ = 0, count_ = 0;
};

class Detector {
 public:
  // Add HOP new samples (-1..1). Returns true when there is a new decision (every 0.512 s).
  bool add(const float* samples) {
    std::memmove(audio_, audio_ + HOP, sizeof(float) * (FFT - HOP));
    std::memcpy(audio_ + FFT - HOP, samples, sizeof(float) * HOP);
    if (++hops_ < FFT / HOP) return false;                        // first spectrum needs 2 hops
    features_.frame(audio_, logs_[frames_ % FRAMES]);
    frames_++;
    if (frames_ < FRAMES || (frames_ - FRAMES) % 16 != 0) return false;

    // subtract the average, then round to 8 bit, oldest frame first
    float mean = 0;
    for (int f = 0; f < FRAMES; f++) for (int b = 0; b < BANDS; b++) mean += logs_[f][b];
    mean /= FRAMES * BANDS;
    for (int f = 0; f < FRAMES; f++)
      for (int b = 0; b < BANDS; b++) {
        float v = std::floor((logs_[(frames_ + f) % FRAMES][b] - mean) * 127 / 8 + 0.5f);
        input[f * BANDS + b] = int8_t(v > 127 ? 127 : v < -127 ? -127 : v);
      }
    score = network_.run(input) * OUTPUT_SCALE;
    in_a_row_ = score > THRESHOLD ? in_a_row_ + 1 : 0;
    alarm = in_a_row_ >= NEEDED_IN_A_ROW;
    return true;
  }

  float score = 0;            // above THRESHOLD = this second sounds like a mosquito
  bool alarm = false;         // true after NEEDED_IN_A_ROW such decisions
  int8_t input[FRAMES * BANDS];

 private:
  Features features_;
  Network network_;
  float audio_[FFT] = {0};
  float logs_[FRAMES][BANDS];
  int hops_ = 0, in_a_row_ = 0;
  uint32_t frames_ = 0;
};

}  // namespace mosquito
