// Runs the ESP32 code on a computer.
//   host demo file.wav            shows a decision for every half second
//   host scores file.wav          one line per decision: score alarm, then the 1280 network inputs
//   host logs file.wav            log energies of every spectrum
//   host decimate < floats24k     tests the 24 kHz -> 8 kHz filter
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "detector.h"
using namespace mosquito;

// Reads a 16-bit, one-channel, 8 kHz WAV file.
static std::vector<float> readWav(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
  std::vector<uint8_t> d;
  uint8_t buffer[4096];
  for (size_t n; (n = std::fread(buffer, 1, sizeof buffer, f)) > 0;) d.insert(d.end(), buffer, buffer + n);
  std::fclose(f);
  auto u16 = [&](size_t i) { return uint32_t(d[i] | d[i + 1] << 8); };
  auto u32 = [&](size_t i) { return u16(i) | u16(i + 2) << 16; };
  bool ok = false;
  std::vector<float> audio;
  for (size_t i = 12; i + 8 <= d.size();) {
    const std::string name(reinterpret_cast<char*>(&d[i]), 4);
    const size_t size = u32(i + 4), body = i + 8;
    if (name == "fmt " && body + 16 <= d.size())
      ok = u16(body) == 1 && u16(body + 2) == 1 && u32(body + 4) == RATE && u16(body + 14) == 16;
    if (name == "data")
      for (size_t k = body; k + 1 < d.size() && k + 1 < body + size; k += 2) audio.push_back(int16_t(u16(k)) / 32768.0f);
    i = body + size + (size & 1);
  }
  if (!ok) { std::fprintf(stderr, "need a WAV file with 8000 Hz, one channel, 16 bit\n"); std::exit(2); }
  return audio;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "decimate") {
    static Decimator d;
    float in, out;
    while (std::fread(&in, 4, 1, stdin) == 1) if (d.add(in, out)) std::printf("%.7g\n", out);
    return 0;
  }
  if (argc < 3) { std::fprintf(stderr, "usage: host demo|scores|logs file.wav\n"); return 2; }
  const std::vector<float> audio = readWav(argv[2]);

  if (mode == "logs") {
    static Features features;
    float out[BANDS];
    for (size_t i = 0; i + FFT <= audio.size(); i += HOP) {
      features.frame(&audio[i], out);
      for (int b = 0; b < BANDS; b++) std::printf("%.6g%c", out[b], b == BANDS - 1 ? '\n' : ' ');
    }
    return 0;
  }

  static Detector detector;
  int decisions = 0, hits = 0;
  bool alarm = false;
  for (size_t i = 0; i + HOP <= audio.size(); i += HOP) {
    if (!detector.add(&audio[i])) continue;
    decisions++;
    hits += detector.score > THRESHOLD;
    alarm |= detector.alarm;
    if (mode == "scores") {
      std::printf("%.7g %d", detector.score, int(detector.alarm));
      for (int k = 0; k < FRAMES * BANDS; k++) std::printf(" %d", detector.input[k]);
      std::printf("\n");
    } else {
      std::printf("%5.1f s  score %6.2f  %s%s\n", double(i + HOP) / RATE, detector.score,
                  detector.score > THRESHOLD ? "mosquito" : "-", detector.alarm ? "  ALARM" : "");
    }
  }
  if (mode == "demo")
    std::printf("%d of %d decisions say mosquito (score above %.2f). Alarm: %s\n", hits, decisions,
                THRESHOLD, alarm ? "YES" : "no");
  return 0;
}
