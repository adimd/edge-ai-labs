// Lab 2: Meet the board (ESP32-S3)
// Answers three commands over USB serial (115200 baud), one per line:
//   INFO   chip, clock, flash, SRAM and PSRAM sizes and what is free
//   MATH   time 1,000,000 integer and float multiply-adds
//   MEM    time reading 64 KB from internal SRAM, PSRAM and flash
// Arduino IDE: board "ESP32S3 Dev Module", USB CDC On Boot: Enabled, PSRAM: OPI PSRAM.

#include <Arduino.h>
#include "esp_heap_caps.h"

static const int N_OPS = 1000000;
static const int MEM_BYTES = 64 * 1024;

// A 64 KB table stored in flash (const data stays in flash on the ESP32-S3).
static const uint8_t flash_table[MEM_BYTES] = {1, 2, 3, 4};

void cmd_info() {
  Serial.printf("chip            %s, %d cores, revision %d\n", ESP.getChipModel(), ESP.getChipCores(), ESP.getChipRevision());
  Serial.printf("cpu clock       %u MHz\n", ESP.getCpuFreqMHz());
  Serial.printf("flash size      %u bytes\n", ESP.getFlashChipSize());
  Serial.printf("sketch size     %u bytes (free for sketch %u)\n", ESP.getSketchSize(), ESP.getFreeSketchSpace());
  Serial.printf("internal SRAM   %u bytes heap, %u free, largest block %u\n",
                ESP.getHeapSize(), ESP.getFreeHeap(), heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
  Serial.printf("PSRAM           %u bytes, %u free\n", ESP.getPsramSize(), ESP.getFreePsram());
  Serial.println("END");
}

void cmd_math() {
  volatile int32_t acc_i = 0;
  volatile float acc_f = 0.0f;
  int32_t a = 3, b = 7;
  float fa = 1.0001f, fb = 0.9999f;

  uint32_t t0 = micros();
  for (int i = 0; i < N_OPS; i++) acc_i = acc_i + a * b;
  uint32_t t_int = micros() - t0;

  t0 = micros();
  for (int i = 0; i < N_OPS; i++) acc_f = acc_f + fa * fb;
  uint32_t t_float = micros() - t0;

  Serial.printf("int32 multiply-add   %u us for %d  (%.2f ns each)\n", t_int, N_OPS, 1000.0 * t_int / N_OPS);
  Serial.printf("float multiply-add   %u us for %d  (%.2f ns each)\n", t_float, N_OPS, 1000.0 * t_float / N_OPS);
  Serial.println("END");
}

uint32_t time_read(const uint8_t *buf) {
  volatile uint32_t sum = 0;
  uint32_t t0 = micros();
  for (int rep = 0; rep < 10; rep++)
    for (int i = 0; i < MEM_BYTES; i++) sum = sum + buf[i];
  return micros() - t0;
}

void cmd_mem() {
  uint8_t *sram = (uint8_t *)heap_caps_malloc(MEM_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  uint8_t *psram = (uint8_t *)heap_caps_malloc(MEM_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (sram) { memcpy(sram, flash_table, MEM_BYTES); Serial.printf("SRAM   read 10 x 64 KB: %u us\n", time_read(sram)); }
  else Serial.println("SRAM   could not allocate 64 KB");
  if (psram) { memcpy(psram, flash_table, MEM_BYTES); Serial.printf("PSRAM  read 10 x 64 KB: %u us\n", time_read(psram)); }
  else Serial.println("PSRAM  not available: check Tools > PSRAM is OPI PSRAM");
  Serial.printf("flash  read 10 x 64 KB: %u us\n", time_read(flash_table));
  free(sram);
  free(psram);
  Serial.println("END");
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("meet_the_board ready: send INFO, MATH or MEM");
}

void loop() {
  if (!Serial.available()) return;
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  cmd.toUpperCase();
  if (cmd == "INFO") cmd_info();
  else if (cmd == "MATH") cmd_math();
  else if (cmd == "MEM") cmd_mem();
  else if (cmd.length()) { Serial.printf("unknown command '%s'\n", cmd.c_str()); Serial.println("END"); }
}
