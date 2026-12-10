// Lab 18: learning a new gesture on the device with nearest centroids.
// Each command is one text line at 115200 baud:
//   RESET                      forget everything
//   ADD <class> <32 numbers>   learn from one example
//   PRED <32 numbers>          print CLASS <k>
//   INFO                       examples per class and memory used
#include <Arduino.h>
#include "centroid.h"

static centroids_t model;

static bool parse_vec(const String &s, int start, float *x) {
  int pos = start;
  for (int i = 0; i < NC_DIM; i++) {
    while (pos < (int)s.length() && s[pos] == ' ') pos++;
    if (pos >= (int)s.length()) return false;
    int end = s.indexOf(' ', pos);
    if (end < 0) end = s.length();
    x[i] = s.substring(pos, end).toFloat();
    pos = end;
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  nc_reset(&model);
  Serial.println("centroid_learner ready: RESET, ADD, PRED, INFO");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  float x[NC_DIM];
  if (line == "RESET") {
    nc_reset(&model);
    Serial.println("OK");
  } else if (line.startsWith("ADD ")) {
    int sp = line.indexOf(' ', 4);
    int cls = line.substring(4, sp).toInt();
    if (sp > 0 && parse_vec(line, sp, x)) { nc_add(&model, cls, x); Serial.println("OK"); }
    else Serial.println("ERROR bad ADD line");
  } else if (line.startsWith("PRED ")) {
    if (parse_vec(line, 5, x)) Serial.printf("CLASS %d\n", nc_predict(&model, x));
    else Serial.println("ERROR bad PRED line");
  } else if (line == "INFO") {
    for (int k = 0; k < NC_MAX_CLASSES; k++)
      if (model.count[k]) Serial.printf("class %d: %u examples\n", k, model.count[k]);
    Serial.printf("memory for the learner: %u bytes\n", (unsigned)sizeof(model));
    Serial.println("OK");
  } else if (line.length()) {
    Serial.println("ERROR unknown command");
  }
  Serial.println("END");
}
