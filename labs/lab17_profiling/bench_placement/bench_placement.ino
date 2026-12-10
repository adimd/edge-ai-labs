// Lab 17: Where should the model live, and which kernel runs it fastest?
// Needs model_data.h in this folder: lab17.py --prepare copies it from Lab 11 or 15.
// Commands (one line each, 115200 baud):
//   INFO                              model size and free memory
//   BENCH <flash|sram|psram> <plain|unrolled> <n>
//                                     time n inferences: prints first, median and min (us)
//   INFER  then WORD_L0_IN raw int8 bytes
//                                     run one input, print CLASS <k>
#include <Arduino.h>
#include <stdlib.h>
#include "esp_heap_caps.h"
#include "model_runner.h"

static const int LAYER_IN[3] = {WORD_L0_IN, WORD_L1_IN, WORD_L2_IN};
static const int LAYER_OUT[3] = {WORD_L0_OUT, WORD_L1_OUT, WORD_L2_OUT};
static placement_t in_flash, in_sram, in_psram;
static bool have_sram = true, have_psram = true;
static int8_t input[WORD_L0_IN];
static float logits[WORD_L2_OUT];
static uint32_t times[1000];

static bool copy_to(placement_t *dst, uint32_t caps) {
  for (int l = 0; l < 3; l++) {
    size_t n = (size_t)LAYER_IN[l] * LAYER_OUT[l];
    int8_t *buf = (int8_t *)heap_caps_malloc(n, caps);
    if (!buf) return false;
    memcpy(buf, in_flash.w[l], n);
    dst->w[l] = buf;
  }
  return true;
}

static int cmp_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return x < y ? -1 : x > y;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  in_flash = placement_flash();
  have_sram = copy_to(&in_sram, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  have_psram = copy_to(&in_psram, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  for (int i = 0; i < WORD_L0_IN; i++) input[i] = (int8_t)((i * 37) % 255 - 127);   // any fixed input
  Serial.println("bench_placement ready: INFO, BENCH, INFER");
}

static void cmd_info() {
  size_t w = 0;
  for (int l = 0; l < 3; l++) w += (size_t)LAYER_IN[l] * LAYER_OUT[l];
  Serial.printf("model %d-%d-%d-%d, %u weight bytes\n", WORD_L0_IN, WORD_L0_OUT, WORD_L1_OUT, WORD_L2_OUT, (unsigned)w);
  Serial.printf("copy in SRAM: %s, copy in PSRAM: %s\n", have_sram ? "yes" : "NO", have_psram ? "yes" : "NO");
  Serial.printf("free internal heap %u, free PSRAM %u, cpu %u MHz\n", ESP.getFreeHeap(), ESP.getFreePsram(), ESP.getCpuFreqMHz());
  Serial.println("END");
}

static void cmd_bench(const String &place, const String &kernel, int n) {
  const placement_t *p = place == "sram" ? (have_sram ? &in_sram : NULL)
                       : place == "psram" ? (have_psram ? &in_psram : NULL) : &in_flash;
  dot_fn dot = kernel == "unrolled" ? dot_unrolled : dot_plain;
  if (!p) { Serial.println("ERROR that placement is not available"); Serial.println("END"); return; }
  if (n < 1) n = 1;
  if (n > 1000) n = 1000;
  int cls = 0;
  for (int i = 0; i < n; i++) {
    uint32_t t0 = micros();
    cls = run_word_model(p, input, logits, dot);
    times[i] = micros() - t0;
  }
  uint32_t first = times[0];
  qsort(times, n, sizeof(uint32_t), cmp_u32);
  Serial.printf("BENCH %s %s first_us %u median_us %u min_us %u class %d\n", place.c_str(), kernel.c_str(),
                first, times[n / 2], times[0], cls);
  Serial.println("END");
}

static void cmd_infer() {
  Serial.setTimeout(3000);
  size_t got = Serial.readBytes((char *)input, WORD_L0_IN);
  if (got != WORD_L0_IN) { Serial.printf("ERROR got %u bytes\n", (unsigned)got); Serial.println("END"); return; }
  int cls = run_word_model(have_sram ? &in_sram : &in_flash, input, logits, dot_unrolled);
  Serial.printf("CLASS %d\n", cls);
  Serial.println("END");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line == "INFO") cmd_info();
  else if (line == "INFER") cmd_infer();
  else if (line.startsWith("BENCH")) {
    int a = line.indexOf(' '), b = line.indexOf(' ', a + 1), c = line.indexOf(' ', b + 1);
    if (a < 0 || b < 0 || c < 0) { Serial.println("usage: BENCH <flash|sram|psram> <plain|unrolled> <n>"); Serial.println("END"); return; }
    cmd_bench(line.substring(a + 1, b), line.substring(b + 1, c), line.substring(c + 1).toInt());
  } else if (line.length()) { Serial.println("unknown command"); Serial.println("END"); }
}
