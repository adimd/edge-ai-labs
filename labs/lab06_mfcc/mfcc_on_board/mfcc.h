// mfcc.h: MFCC in plain C, step for step the same as edgelab/features.py.
// 640-sample frames (40 ms), hop 320 (20 ms), FFT 1024, 40 mel bands, 13 coefficients.
// One second at 16 kHz gives 49 frames x 13 = 637 numbers.
// No Arduino calls: tested on a laptop with gcc against the Python version.
#pragma once
#include <math.h>
#include <stdint.h>

#define MF_SR 16000
#define MF_FRAME 640
#define MF_HOP 320
#define MF_NFFT 1024
#define MF_NBINS (MF_NFFT / 2 + 1)
#define MF_NMELS 40
#define MF_NMFCC 13

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static float mf_window[MF_FRAME];
static int mf_bins[MF_NMELS + 2];
static float mf_dct[MF_NMFCC][MF_NMELS];
static float mf_re[MF_NFFT], mf_im[MF_NFFT];

static double mf_hz_to_mel(double f) { return 2595.0 * log10(1.0 + f / 700.0); }
static double mf_mel_to_hz(double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); }

static void mfcc_init(void) {
  for (int n = 0; n < MF_FRAME; n++) mf_window[n] = (float)(0.54 - 0.46 * cos(2 * M_PI * n / (MF_FRAME - 1)));
  double lo = mf_hz_to_mel(20.0), hi = mf_hz_to_mel(MF_SR / 2.0);
  for (int i = 0; i < MF_NMELS + 2; i++) {
    double mel = lo + (hi - lo) * i / (MF_NMELS + 1);
    mf_bins[i] = (int)floor((MF_NFFT + 1) * mf_mel_to_hz(mel) / MF_SR);
  }
  for (int k = 0; k < MF_NMFCC; k++)
    for (int n = 0; n < MF_NMELS; n++) {
      double v = cos(M_PI * k * (2 * n + 1) / (2.0 * MF_NMELS)) * sqrt(2.0 / MF_NMELS);
      mf_dct[k][n] = (float)(k == 0 ? v / sqrt(2.0) : v);
    }
}

// In-place radix-2 FFT (n must be a power of two).
static void mf_fft(float *re, float *im, int n) {
  for (int i = 1, j = 0; i < n; i++) {               // bit-reversal permutation
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (int len = 2; len <= n; len <<= 1) {
    double ang = -2 * M_PI / len;
    float wr = (float)cos(ang), wi = (float)sin(ang);
    for (int i = 0; i < n; i += len) {
      float cr = 1, ci = 0;
      for (int k = 0; k < len / 2; k++) {
        int a = i + k, b = i + k + len / 2;
        float xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        float t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

// MFCC of one frame of MF_FRAME samples (scaled to [-1, 1]) into out[MF_NMFCC].
static void mfcc_frame(const float *x, float *out) {
  for (int n = 0; n < MF_NFFT; n++) { mf_re[n] = n < MF_FRAME ? x[n] * mf_window[n] : 0; mf_im[n] = 0; }
  mf_fft(mf_re, mf_im, MF_NFFT);
  float logmel[MF_NMELS];
  for (int m = 1; m <= MF_NMELS; m++) {
    int lo = mf_bins[m - 1], c = mf_bins[m], hi = mf_bins[m + 1];
    double e = 0;
    for (int k = lo; k < hi; k++) {
      double w = k < c ? (double)(k - lo) / (c - lo > 0 ? c - lo : 1) : (double)(hi - k) / (hi - c > 0 ? hi - c : 1);
      double p = ((double)mf_re[k] * mf_re[k] + (double)mf_im[k] * mf_im[k]) / MF_NFFT;
      e += w * p;
    }
    logmel[m - 1] = (float)log(e + 1e-6);
  }
  for (int k = 0; k < MF_NMFCC; k++) {
    float s = 0;
    for (int n = 0; n < MF_NMELS; n++) s += mf_dct[k][n] * logmel[n];
    out[k] = s;
  }
}

// MFCC of one second of int16 audio: out must hold 49 x 13 floats.
static int mfcc_clip(const int16_t *audio, int n_samples, float *out) {
  static float frame[MF_FRAME];
  int n_frames = 1 + (n_samples - MF_FRAME) / MF_HOP;
  for (int f = 0; f < n_frames; f++) {
    for (int i = 0; i < MF_FRAME; i++) frame[i] = audio[f * MF_HOP + i] / 32768.0f;
    mfcc_frame(frame, out + f * MF_NMFCC);
  }
  return n_frames;
}
