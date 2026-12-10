// dense_int8.h: integer-only dense layers, the same arithmetic as edgelab/quant.py.
// Plain C (no Arduino calls), so it is also compiled and checked on a laptop.
#pragma once
#include <stdint.h>

static inline int8_t requantize(int32_t acc, int32_t m0, int32_t rshift, int32_t zout) {
  int64_t prod = (int64_t)acc * (int64_t)m0;
  int32_t v = (int32_t)((prod + ((int64_t)1 << (rshift - 1))) >> rshift) + zout;
  int32_t lo = zout > -128 ? zout : -128;          // ReLU: real 0 is zout
  if (v < lo) v = lo;
  if (v > 127) v = 127;
  return (int8_t)v;
}

// Kernel 0: the plain loop. w is [n_out][n_in].
static inline int32_t dot_plain(const int8_t *x, const int8_t *w, int n, int32_t zin) {
  int32_t acc = 0;
  for (int i = 0; i < n; i++) acc += ((int32_t)x[i] - zin) * (int32_t)w[i];
  return acc;
}

// Kernel 1: the zero point taken out of the loop, and the loop unrolled by 4.
//   sum (x - zin) * w  =  sum x*w  -  zin * sum w
static inline int32_t dot_unrolled(const int8_t *x, const int8_t *w, int n, int32_t zin) {
  int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, sw = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    a0 += x[i] * w[i];
    a1 += x[i + 1] * w[i + 1];
    a2 += x[i + 2] * w[i + 2];
    a3 += x[i + 3] * w[i + 3];
    sw += w[i] + w[i + 1] + w[i + 2] + w[i + 3];
  }
  for (; i < n; i++) { a0 += x[i] * w[i]; sw += w[i]; }
  return a0 + a1 + a2 + a3 - zin * sw;
}

typedef int32_t (*dot_fn)(const int8_t *, const int8_t *, int, int32_t);

// Hidden layer: int8 in -> int8 out (with ReLU).
static inline void dense_hidden(const int8_t *x, int n_in, const int8_t *w, const int32_t *b,
                                const int32_t *m0, const int32_t *rshift, int32_t zin, int32_t zout,
                                int8_t *y, int n_out, dot_fn dot) {
  for (int j = 0; j < n_out; j++)
    y[j] = requantize(dot(x, w + j * n_in, n_in, zin) + b[j], m0[j], rshift[j], zout);
}

// Last layer: int8 in -> real-valued logits; returns the index of the largest.
static inline int dense_last(const int8_t *x, int n_in, const int8_t *w, const int32_t *b,
                             const float *out_scale, int32_t zin, float *logits, int n_out, dot_fn dot) {
  int best = 0;
  for (int j = 0; j < n_out; j++) {
    logits[j] = (float)(dot(x, w + j * n_in, n_in, zin) + b[j]) * out_scale[j];
    if (logits[j] > logits[best]) best = j;
  }
  return best;
}

static inline int8_t quantize_input(float v, float scale, int32_t zp) {
  float q = v / scale;
  int32_t r = (int32_t)(q >= 0 ? q + 0.5f : q - 0.5f) + zp;
  if (r < -128) r = -128;
  if (r > 127) r = 127;
  return (int8_t)r;
}
