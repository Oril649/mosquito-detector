// The 8-bit neural network. Same whole-number maths as int_forward() in mosquito/quantize.py.
#pragma once
#include <cstdint>
#include <cstring>

#include "features.h"
#include "model_data.h"

namespace mosquito {

class Network {
 public:
  // input: FRAMES x BANDS features as int8. Returns a whole-number score.
  int32_t run(const int8_t* input) {
    conv<1, 8, FRAMES, BANDS>(input, a_, CONV1_WEIGHTS, CONV1_BIAS, CONV1_MULTIPLIER);
    conv<8, 16, FRAMES / 2, BANDS / 2>(a_, b_, CONV2_WEIGHTS, CONV2_BIAS, CONV2_MULTIPLIER);
    conv<16, 24, FRAMES / 4, BANDS / 4>(b_, c_, CONV3_WEIGHTS, CONV3_BIAS, CONV3_MULTIPLIER);
    const int H = FRAMES / 8, W = BANDS / 8;
    int32_t score = OUTPUT_BIAS[0];
    for (int ch = 0; ch < 24; ch++)
      for (int x = 0; x < W; x++) {
        int32_t sum = 0;                                          // add up the time steps
        for (int y = 0; y < H; y++) sum += c_[(ch * H + y) * W + x];
        score += sum * OUTPUT_WEIGHTS[ch * W + x];
      }
    return score;
  }

 private:
  // 3x3 convolution with stride 2 and a border of one zero, then scaling back to 0..127.
  template <int IN, int OUT, int H, int W>
  static void conv(const int8_t* in, int8_t* out, const int8_t* weights, const int32_t* bias,
                   const int32_t* multiplier) {
    for (int o = 0; o < OUT; o++)
      for (int y = 0; y < H; y += 2)
        for (int x = 0; x < W; x += 2) {
          int32_t sum = bias[o];
          const int8_t* w = weights + o * IN * 9;
          for (int i = 0; i < IN; i++)
            for (int dy = -1; dy <= 1; dy++)
              for (int dx = -1; dx <= 1; dx++, w++) {
                const int yy = y + dy, xx = x + dx;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) sum += *w * in[(i * H + yy) * W + xx];
              }
          const int64_t scaled = (int64_t(sum) * multiplier[o] + (int64_t(1) << (SHIFT - 1))) >> SHIFT;
          *out++ = scaled < 0 ? 0 : scaled > 127 ? 127 : int8_t(scaled);      // the 0 is the ReLU
        }
  }

  int8_t a_[8 * (FRAMES / 2) * (BANDS / 2)];
  int8_t b_[16 * (FRAMES / 4) * (BANDS / 4)];
  int8_t c_[24 * (FRAMES / 8) * (BANDS / 8)];
};

}  // namespace mosquito
