// model_runner.h: runs the 3-layer word model exported by edgelab (model_data.h),
// with its weights wherever the caller puts them (flash, SRAM or PSRAM).
#pragma once
#include "dense_int8.h"
#include "model_data.h"

typedef struct {
  const int8_t *w[3];       // weights of each layer, [out][in]
} placement_t;

static inline placement_t placement_flash(void) {
  placement_t p = {{word_l0_w, word_l1_w, word_l2_w}};
  return p;
}

// x: already-quantised int8 input of WORD_L0_IN values. Returns the class.
static inline int run_word_model(const placement_t *p, const int8_t *x, float *logits, dot_fn dot) {
  static int8_t h0[WORD_L0_OUT], h1[WORD_L1_OUT];
  dense_hidden(x, WORD_L0_IN, p->w[0], word_l0_b, word_l0_m0, word_l0_rshift, word_l0_zin, word_l0_zout,
               h0, WORD_L0_OUT, dot);
  dense_hidden(h0, WORD_L1_IN, p->w[1], word_l1_b, word_l1_m0, word_l1_rshift, word_l1_zin, word_l1_zout,
               h1, WORD_L1_OUT, dot);
  return dense_last(h1, WORD_L2_IN, p->w[2], word_l2_b, word_l2_out_scale, word_l2_zin, logits, WORD_L2_OUT, dot);
}
