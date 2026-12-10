// stream_core.h: packet parser, ring buffer and sliding windows for Lab 5.
// Plain C, no Arduino calls, so it can be tested on a laptop with gcc as well.
//
// Packet = A5 5A | seq (uint16 LE) | n (uint16 LE) | n samples int16 LE | checksum (uint8)
// checksum = sum of the sample bytes, modulo 256.
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>

#define RB_SIZE 16000          // one second of audio at 16 kHz
#define WIN 640                // 40 ms window
#define HOP 320                // a new window every 20 ms
#define MAX_N 512

typedef struct {
  int16_t buf[RB_SIZE];
  uint32_t head;               // where the next sample goes
  uint32_t total;              // samples ever pushed
} ring_t;

static inline void rb_push(ring_t *r, int16_t v) {
  r->buf[r->head] = v;
  r->head = (r->head + 1) % RB_SIZE;
  r->total++;
}

// Copy the newest n samples, oldest first.
static inline void rb_latest(const ring_t *r, int16_t *out, int n) {
  uint32_t start = (r->head + RB_SIZE - n) % RB_SIZE;
  for (int i = 0; i < n; i++) out[i] = r->buf[(start + i) % RB_SIZE];
}

typedef struct {
  int state;                   // 0,1 sync; 2..5 header; 6 payload; 7 checksum
  uint16_t seq, n, got;
  uint8_t hdr[4];
  uint8_t payload[2 * MAX_N];
  uint8_t sum;
  // statistics
  uint32_t packets, bad_checksum, dropped_packets, samples;
  int32_t last_seq;
} parser_t;

static inline void parser_init(parser_t *p) {
  memset(p, 0, sizeof(*p));
  p->last_seq = -1;
}

// Feed one byte. Returns 1 when a good packet is complete (its samples are in payload).
static inline int parser_feed(parser_t *p, uint8_t b) {
  switch (p->state) {
    case 0: p->state = (b == 0xA5) ? 1 : 0; return 0;
    case 1: p->state = (b == 0x5A) ? 2 : (b == 0xA5 ? 1 : 0); return 0;
    case 2: case 3: case 4: case 5:
      p->hdr[p->state - 2] = b;
      if (++p->state == 6) {
        p->seq = (uint16_t)(p->hdr[0] | (p->hdr[1] << 8));
        p->n = (uint16_t)(p->hdr[2] | (p->hdr[3] << 8));
        p->got = 0; p->sum = 0;
        if (p->n == 0 || p->n > MAX_N) p->state = 0;   // not a real header: resync
      }
      return 0;
    case 6:
      p->payload[p->got++] = b;
      p->sum = (uint8_t)(p->sum + b);
      if (p->got == 2 * p->n) p->state = 7;
      return 0;
    case 7:
      p->state = 0;
      if (b != p->sum) { p->bad_checksum++; return 0; }
      if (p->last_seq >= 0) {
        uint16_t expected = (uint16_t)(p->last_seq + 1);
        p->dropped_packets += (uint16_t)(p->seq - expected);
      }
      p->last_seq = p->seq;
      p->packets++;
      p->samples += p->n;
      return 1;
  }
  p->state = 0;
  return 0;
}

static inline int16_t parser_sample(const parser_t *p, int i) {
  return (int16_t)(p->payload[2 * i] | (p->payload[2 * i + 1] << 8));
}

// Root-mean-square of a window, as a fraction of full scale.
static inline float window_rms(const int16_t *w, int n) {
  double acc = 0;
  for (int i = 0; i < n; i++) acc += (double)w[i] * w[i];
  return (float)(sqrt(acc / n) / 32768.0);
}
