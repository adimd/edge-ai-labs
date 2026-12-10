// Runs the board's centroid.h on a laptop. Input lines: "ADD <class> <32 numbers>" or "PRED <32 numbers>".
// Prints one class per PRED line. Build: gcc -O2 -I ../centroid_learner centroid_native.c -o centroid_native
#include <stdio.h>
#include <string.h>
#include "centroid.h"

int main(int argc, char **argv) {
  static centroids_t c;
  char cmd[8];
  float x[NC_DIM];
  FILE *f = fopen(argv[1], "r");
  if (!f) return 1;
  nc_reset(&c);
  while (fscanf(f, "%7s", cmd) == 1) {
    int cls = 0;
    if (!strcmp(cmd, "ADD") && fscanf(f, "%d", &cls) != 1) return 1;
    for (int i = 0; i < NC_DIM; i++) if (fscanf(f, "%f", &x[i]) != 1) return 1;
    if (!strcmp(cmd, "ADD")) nc_add(&c, cls, x);
    else printf("%d\n", nc_predict(&c, x));
  }
  return 0;
}
