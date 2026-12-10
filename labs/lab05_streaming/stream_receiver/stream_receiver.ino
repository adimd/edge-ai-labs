// Lab 5: Streaming sensor data. Receives 16 kHz audio packets from lab05.py,
// keeps the last second in a ring buffer, and makes a 40 ms window every 20 ms.
// Once a second it prints:  STAT packets bad dropped samples windows loud_windows max_rms_x1000
#include <Arduino.h>
#include "stream_core.h"

static ring_t ring;
static parser_t parser;
static int16_t window_buf[WIN];
static uint32_t since_last_window = 0, windows = 0, loud_windows = 0;
static float max_rms = 0;
static uint32_t last_report = 0;
static const float LOUD = 0.05f;      // a window louder than this probably holds a word

void setup() {
  Serial.setRxBufferSize(8192);       // room for bursts while we are busy
  Serial.begin(921600);
  parser_init(&parser);
  memset(&ring, 0, sizeof(ring));
}

void loop() {
  while (Serial.available()) {
    if (parser_feed(&parser, (uint8_t)Serial.read())) {
      for (int i = 0; i < parser.n; i++) {
        rb_push(&ring, parser_sample(&parser, i));
        if (++since_last_window >= HOP && ring.total >= WIN) {
          since_last_window = 0;
          rb_latest(&ring, window_buf, WIN);
          float r = window_rms(window_buf, WIN);
          windows++;
          if (r > LOUD) loud_windows++;
          if (r > max_rms) max_rms = r;
        }
      }
    }
  }
  if (millis() - last_report >= 1000) {
    last_report = millis();
    Serial.printf("STAT %u %u %u %u %u %u %d\n", parser.packets, parser.bad_checksum,
                  parser.dropped_packets, parser.samples, windows, loud_windows, (int)(max_rms * 1000));
  }
}
