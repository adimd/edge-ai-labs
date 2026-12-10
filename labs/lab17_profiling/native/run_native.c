// Runs the board's integer model code on a laptop.
// Reads N inputs of WORD_L0_IN int8 values from a file; prints "plain unrolled" classes per input.
// Build: gcc -O2 -I ../bench_placement run_native.c -o run_native
#include <stdio.h>
#include "model_runner.h"

int main(int argc, char **argv) {
  static int8_t x[WORD_L0_IN];
  float logits[WORD_L2_OUT];
  FILE *f = fopen(argv[1], "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
  placement_t p = placement_flash();
  while (fread(x, 1, WORD_L0_IN, f) == WORD_L0_IN) {
    int a = run_word_model(&p, x, logits, dot_plain);
    int b = run_word_model(&p, x, logits, dot_unrolled);
    printf("%d %d\n", a, b);
  }
  return 0;
}
