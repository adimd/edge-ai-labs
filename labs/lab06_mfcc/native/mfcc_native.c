// Runs the board's mfcc.h on a laptop: reads raw int16 audio from a file, prints 49 x 13 numbers.
// Build: gcc -O2 -I ../mfcc_on_board mfcc_native.c -lm -o mfcc_native
#include <stdio.h>
#include "mfcc.h"

int main(int argc, char **argv) {
  static int16_t audio[MF_SR];
  static float out[49 * MF_NMFCC];
  FILE *f = fopen(argv[1], "rb");
  if (!f || fread(audio, 2, MF_SR, f) != MF_SR) { fprintf(stderr, "need 16000 int16 samples\n"); return 1; }
  mfcc_init();
  int frames = mfcc_clip(audio, MF_SR, out);
  for (int i = 0; i < frames * MF_NMFCC; i++) printf("%.6f%c", out[i], i % MF_NMFCC == MF_NMFCC - 1 ? '\n' : ' ');
  return 0;
}
