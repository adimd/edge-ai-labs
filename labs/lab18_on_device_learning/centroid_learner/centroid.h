// centroid.h: nearest-centroid learning on the device. No gradients, no training loop:
// each class keeps a running sum of its feature vectors; prediction = closest mean.
// Plain C, tested on a laptop as well.
#pragma once
#include <stdint.h>
#include <string.h>

#define NC_DIM 32
#define NC_MAX_CLASSES 10

typedef struct {
  float sum[NC_MAX_CLASSES][NC_DIM];
  uint32_t count[NC_MAX_CLASSES];
} centroids_t;

static inline void nc_reset(centroids_t *c) { memset(c, 0, sizeof(*c)); }

static inline void nc_add(centroids_t *c, int cls, const float *x) {
  if (cls < 0 || cls >= NC_MAX_CLASSES) return;
  for (int i = 0; i < NC_DIM; i++) c->sum[cls][i] += x[i];
  c->count[cls]++;
}

// Returns the class whose mean is closest (squared Euclidean distance), or -1 if none.
static inline int nc_predict(const centroids_t *c, const float *x) {
  int best = -1;
  float best_d = 0;
  for (int k = 0; k < NC_MAX_CLASSES; k++) {
    if (!c->count[k]) continue;
    float d = 0;
    for (int i = 0; i < NC_DIM; i++) {
      float diff = x[i] - c->sum[k][i] / (float)c->count[k];
      d += diff * diff;
    }
    if (best < 0 || d < best_d) { best = k; best_d = d; }
  }
  return best;
}
