// Runs Lab 5's stream_core.h on a laptop over a recorded byte stream and prints the receiver's counts.
#include <stdio.h>
#include "stream_core.h"

static ring_t ring;
static parser_t p;
static int16_t wb[WIN];

int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb");
  if (!f) return 1;
  int c;
  uint32_t since = 0, win = 0, loud = 0;
  float mx = 0;
  parser_init(&p);
  while ((c = fgetc(f)) != EOF) {
    if (!parser_feed(&p, (uint8_t)c)) continue;
    for (int i = 0; i < p.n; i++) {
      rb_push(&ring, parser_sample(&p, i));
      if (++since >= HOP && ring.total >= WIN) {
        since = 0;
        rb_latest(&ring, wb, WIN);
        float r = window_rms(wb, WIN);
        win++;
        if (r > 0.05f) loud++;
        if (r > mx) mx = r;
      }
    }
  }
  printf("%u %u %u %u %u %u %d\n", p.packets, p.bad_checksum, p.dropped_packets, p.samples, win, loud, (int)(mx * 1000));
  return 0;
}
