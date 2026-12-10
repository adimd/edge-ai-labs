// Lab 6: MFCC on the board.
// Receives one second of 16 kHz audio (32,000 bytes, int16 little-endian) after the line "CLIP",
// computes MFCC with mfcc.h, and sends back 637 numbers, then the time taken, then END.
#include <Arduino.h>
#include "mfcc.h"

static int16_t audio[MF_SR];
static float coeffs[49 * MF_NMFCC];

void setup() {
  Serial.setRxBufferSize(8192);
  Serial.begin(921600);
  mfcc_init();
}

void loop() {
  if (!Serial.available()) return;
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  if (cmd != "CLIP") return;
  Serial.setTimeout(5000);
  size_t got = Serial.readBytes((char *)audio, sizeof(audio));
  if (got < sizeof(audio)) { Serial.printf("ERROR got %u bytes\n", (unsigned)got); Serial.println("END"); return; }
  uint32_t t0 = micros();
  int frames = mfcc_clip(audio, MF_SR, coeffs);
  uint32_t t = micros() - t0;
  for (int i = 0; i < frames * MF_NMFCC; i++) {
    Serial.print(coeffs[i], 5);
    Serial.print(i % MF_NMFCC == MF_NMFCC - 1 ? '\n' : ' ');
  }
  Serial.printf("TIME_US %u\n", t);
  Serial.println("END");
}
