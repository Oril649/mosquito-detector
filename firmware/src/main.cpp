// Mosquito detector for an ESP32 with one ICS-43434 (I2S) microphone.
// All the maths is in ../cpp, which is tested on the computer. This file only reads the
// microphone and shows the result. It has not been run on real hardware yet.
#include <Arduino.h>
#include <driver/i2s.h>

#include "detector.h"

constexpr int PIN_MIC_BCLK = 26;      // same wiring as microphone 0 of the mosquito drone base
constexpr int PIN_MIC_WS = 25;
constexpr int PIN_MIC_DATA = 27;
constexpr int PIN_ALARM_LED = 2;      // blue light on most ESP32 boards
constexpr int MIC_RATE = 24000;       // the microphone needs at least 23 kHz for best quality
constexpr i2s_port_t MIC_PORT = I2S_NUM_0;

static mosquito::Decimator decimator;
static mosquito::Detector detector;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_ALARM_LED, OUTPUT);

  i2s_config_t config = {};
  config.mode = i2s_mode_t(I2S_MODE_MASTER | I2S_MODE_RX);
  config.sample_rate = MIC_RATE;
  config.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;       // 24 useful bits at the top
  config.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;        // L/R pin of the microphone to GND
  config.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  config.dma_buf_count = 8;                                 // 8 x 384 samples = 128 ms of reserve
  config.dma_buf_len = 384;
  ESP_ERROR_CHECK(i2s_driver_install(MIC_PORT, &config, 0, nullptr));

  i2s_pin_config_t pins = {};
  pins.mck_io_num = I2S_PIN_NO_CHANGE;
  pins.bck_io_num = PIN_MIC_BCLK;
  pins.ws_io_num = PIN_MIC_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = PIN_MIC_DATA;
  ESP_ERROR_CHECK(i2s_set_pin(MIC_PORT, &pins));

  Serial.printf("Mosquito detector. Working memory: %u bytes\n", unsigned(sizeof detector + sizeof decimator));
}

void loop() {
  static int32_t raw[mosquito::HOP * 3];
  static float audio[mosquito::HOP];
  size_t bytes = 0;
  i2s_read(MIC_PORT, raw, sizeof raw, &bytes, portMAX_DELAY);
  if (bytes != sizeof raw) return;

  int n = 0;
  for (int32_t sample : raw) {
    float out;
    if (decimator.add(sample / 2147483648.0f, out)) audio[n++] = out;
  }

  const uint32_t start = micros();
  if (!detector.add(audio)) return;
  const uint32_t used = micros() - start;       // spectrum + network, must stay far below 32000
  digitalWrite(PIN_ALARM_LED, detector.alarm);
  Serial.printf("score %.2f  %s%s  (%u us)\n", detector.score,
                detector.score > mosquito::THRESHOLD ? "mosquito" : "-", detector.alarm ? "  ALARM" : "", unsigned(used));
}
