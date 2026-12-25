// clang -O3 -mcpu=apple-m4 -o kern kern.c ; ./kern check | ./kern <kernel> <repeats> (for time -l) | ./kern bench
#include "kern.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define N 2048
#define IN static __attribute__((noinline)) void
static uint8_t ft2[N * 36 + 16], ft3[N * 52 + 16], p4[N * 68], p2[N * 36 + 16], p3[N * 52], ft2t[N * 36], old[N * 17 + 16], oldu[N * 16 + 16], oldv[N * 16 + 16];
static int8_t q[128], ql[128], tab[128]; static float qf[128], fout[N];
static Tables T2, T3; static int32_t out[N], ref[N];
#define LOADQ int8x16_t Q[8]; for (int a = 0; a < 8; a++) Q[a] = vld1q_s8(q + 16 * a)
#define SUM(l) ({ int32x4_t s = vdupq_n_s32(0); for (int a = 0; a < 8; a++) s = vdotq_s32(s, l[a], Q[a]); vaddvq_s32(s); })
static inline __attribute__((always_inline)) void ft(const uint8_t *p, const int B, const Tables *T) {
  LOADQ; int8x16x4_t b = {{vld1q_s8(T->base), vld1q_s8(T->base + 16)}}, m = vld1q_s8_x4(T->more);
  for (int t = 0; t < N; t++) { int8x16_t l[8]; decode_neon(p + t * SIZE(B), B, &b, &m, l); out[t] = SUM(l); }
}
IN k_ft2(void) { ft(ft2, 2, &T2); }
IN k_ft3(void) { ft(ft3, 3, &T3); }
IN k_ft2x2(void) {  // 15-bit Query in two planes
  LOADQ; int8x16_t L[8]; for (int a = 0; a < 8; a++) L[a] = vld1q_s8(ql + 16 * a);
  int8x16x4_t b = {{vld1q_s8(T2.base), vld1q_s8(T2.base + 16)}}, m = vld1q_s8_x4(T2.more);
  for (int t = 0; t < N; t++) { int8x16_t l[8]; decode_neon(ft2 + t * 36, 2, &b, &m, l); int32x4_t h = vdupq_n_s32(0), g = h;
    for (int a = 0; a < 8; a++) h = vdotq_s32(h, l[a], Q[a]), g = vdotq_s32(g, l[a], L[a]); out[t] = vaddvq_s32(vaddq_s32(vshlq_n_s32(h, 7), g)); }
}
IN k_ft2f(void) {  // float Query
  int8x16x4_t b = {{vld1q_s8(T2.base), vld1q_s8(T2.base + 16)}}, m = vld1q_s8_x4(T2.more);
  for (int t = 0; t < N; t++) { int8x16_t l[8]; decode_neon(ft2 + t * 36, 2, &b, &m, l); float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int a = 0; a < 8; a++) { int16x8_t x = vmovl_s8(vget_low_s8(l[a])), y = vmovl_high_s8(l[a]); const float *f = qf + 16 * a;
      s[0] = vfmaq_f32(s[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), vld1q_f32(f)); s[1] = vfmaq_f32(s[1], vcvtq_f32_s32(vmovl_high_s16(x)), vld1q_f32(f + 4));
      s[2] = vfmaq_f32(s[2], vcvtq_f32_s32(vmovl_s16(vget_low_s16(y))), vld1q_f32(f + 8)); s[3] = vfmaq_f32(s[3], vcvtq_f32_s32(vmovl_high_s16(y)), vld1q_f32(f + 12)); }
    fout[t] = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))); }
}
// Values: out[j] += weight[t] * level[t][j] for 7-bit weights; four tokens are interleaved for sdot
static int32_t acc[128]; static int8_t wt[N];
IN k_ft2v(void) {
  int8x16x4_t b = {{vld1q_s8(T2.base), vld1q_s8(T2.base + 16)}}, m = vld1q_s8_x4(T2.more); memset(acc, 0, sizeof acc);
  for (int t = 0; t < N; t += 4) { int8x16_t l[4][8]; for (int h = 0; h < 4; h++) decode_neon(ft2 + (t + h) * 36, 2, &b, &m, l[h]); int8x16_t w = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t *)(wt + t)));
    for (int a = 0; a < 8; a++) { int8x16x2_t x = vzipq_s8(l[0][a], l[1][a]), y = vzipq_s8(l[2][a], l[3][a]); int32_t *o = acc + 16 * a;
      for (int h = 0; h < 2; h++) { int16x8x2_t z = vzipq_s16(vreinterpretq_s16_s8(x.val[h]), vreinterpretq_s16_s8(y.val[h])); for (int g = 0; g < 2; g++, o += 4) vst1q_s32(o, vdotq_s32(vld1q_s32(o), vreinterpretq_s8_s16(z.val[g]), w)); } } }
}
IN k_p4v(void) {  // perf/kvkern sums<4,1>: 16 tokens in 16-bit sums, then widened
  uint8x16_t m = U8(15); memset(acc, 0, sizeof acc);
  for (int g = 0; g < N; g += 16) { uint16x8_t s[16]; for (int a = 0; a < 16; a++) s[a] = vdupq_n_u16(0);
    for (int t = g; t < g + 16; t++) { uint8x16_t w = U8((uint8_t)wt[t]); for (int a = 0; a < 4; a++) { uint8x16_t b = vld1q_u8(p4 + t * 68 + 16 * a), l = vandq_u8(b, m), h = vshrq_n_u8(b, 4);
        s[2 * a] = vmlal_u8(s[2 * a], vget_low_u8(l), vget_low_u8(w)); s[2 * a + 1] = vmlal_high_u8(s[2 * a + 1], l, w); s[8 + 2 * a] = vmlal_u8(s[8 + 2 * a], vget_low_u8(h), vget_low_u8(w)); s[9 + 2 * a] = vmlal_high_u8(s[9 + 2 * a], h, w); } }
    for (int a = 0; a < 16; a++) { int32_t *o = acc + 8 * a; vst1q_s32(o, vreinterpretq_s32_u32(vaddw_u16(vreinterpretq_u32_s32(vld1q_s32(o)), vget_low_u16(s[a])))); vst1q_s32(o + 4, vreinterpretq_s32_u32(vaddw_high_u16(vreinterpretq_u32_s32(vld1q_s32(o + 4)), s[a]))); } }
}
IN k_p4f(void) {  // the engine's Int4 kernel with a float Query (kernels/simd_arm.rs:505): zip to element order, widen, fused multiply-add
  int16x8_t bias = vdupq_n_s16(-8);
  for (int t = 0; t < N; t++) { float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int j = 0; j < 8; j++) { uint8x8_t b = vld1_u8(p4 + t * 68 + 8 * j), lo = vand_u8(b, vdup_n_u8(15)), hi = vshr_n_u8(b, 4); const float *f = qf + 16 * j;
      for (int h = 0; h < 2; h++) { int16x8_t x = vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(h ? vzip2_u8(lo, hi) : vzip1_u8(lo, hi))), bias);
        s[2 * h] = vfmaq_f32(s[2 * h], vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), vld1q_f32(f + 8 * h)); s[2 * h + 1] = vfmaq_f32(s[2 * h + 1], vcvtq_f32_s32(vmovl_high_s16(x)), vld1q_f32(f + 8 * h + 4)); } }
    fout[t] = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))); }
}
IN k_p4(void) {  // perf/kvkern dots<4,1>: plain 4-bit codes, no table
  LOADQ; uint8x16_t m = U8(15);
  for (int t = 0; t < N; t++) { int8x16_t l[8]; for (int a = 0; a < 4; a++) { uint8x16_t b = vld1q_u8(p4 + t * 68 + 16 * a); l[a] = vreinterpretq_s8_u8(vandq_u8(b, m)); l[a + 4] = vreinterpretq_s8_u8(vshrq_n_u8(b, 4)); } out[t] = SUM(l); }
}
IN k_p4t(void) {  // plain 4-bit codes with a table of levels
  LOADQ; uint8x16_t m = U8(15); int8x16_t T = vld1q_s8(tab);
  for (int t = 0; t < N; t++) { int8x16_t l[8]; for (int a = 0; a < 4; a++) { uint8x16_t b = vld1q_u8(p4 + t * 68 + 16 * a); l[a] = vqtbl1q_s8(T, vandq_u8(b, m)); l[a + 4] = vqtbl1q_s8(T, vshrq_n_u8(b, 4)); } out[t] = SUM(l); }
}
IN k_p2(void) {  // plain 2-bit codes, planar
  LOADQ; uint8x16_t m = U8(3);
  for (int t = 0; t < N; t++) { int8x16_t l[8]; for (int a = 0; a < 2; a++) { uint8x16_t b = vld1q_u8(p2 + t * 36 + 16 * a);
      l[a] = vreinterpretq_s8_u8(vandq_u8(b, m)); l[a + 2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b, 2), m)); l[a + 4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b, 4), m)); l[a + 6] = vreinterpretq_s8_u8(vshrq_n_u8(b, 6)); } out[t] = SUM(l); }
}
IN k_p3(void) {  // plain 3-bit codes, perf/kvkern
  LOADQ; uint8x16_t m = U8(7);
  for (int t = 0; t < N; t++) { uint8x16x3_t b = vld3q_u8(p3 + t * 52); uint8x16_t c[8] = {vandq_u8(b.val[0], m), vandq_u8(vshrq_n_u8(b.val[0], 3), m), vandq_u8(vsliq_n_u8(vshrq_n_u8(b.val[0], 6), b.val[1], 2), m), vandq_u8(vshrq_n_u8(b.val[1], 1), m),
      vandq_u8(vshrq_n_u8(b.val[1], 4), m), vandq_u8(vsliq_n_u8(vshrq_n_u8(b.val[1], 7), b.val[2], 1), m), vandq_u8(vshrq_n_u8(b.val[2], 2), m), vshrq_n_u8(b.val[2], 5)}; int8x16_t l[8]; for (int a = 0; a < 8; a++) l[a] = vreinterpretq_s8_u8(c[a]); out[t] = SUM(l); }
}
// Read path of today's 16-state code as written in algo-codes/dot.c (64 entries, bit planes), without its 20 extra bits.
static const uint8_t R1[16] = {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2}; static const int8_t SR[16] = {0, -1, -2, -3, -4, -5, -6, -7, 0, -1, -2, -3, -4, -5, -6, -7}, SL[16] = {8, 7, 6, 5, 4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1};
static inline uint8x16_t win(const uint8_t *a) { uint8x16_t b = vreinterpretq_u8_u32(vld1q_dup_u32((const uint32_t *)a)); return vandq_u8(vorrq_u8(vshlq_u8(vqtbl1q_u8(b, vld1q_u8(TWO)), vld1q_s8(SR)), vshlq_u8(vqtbl1q_u8(b, vld1q_u8(R1)), vld1q_s8(SL))), U8(31)); }
static inline uint8x16_t plane(const uint8_t *a, int w) { return vandq_u8(vtstq_u8(vqtbl1q_u8(vreinterpretq_u8_u16(vld1q_dup_u16((const uint16_t *)a)), vld1q_u8(TWO)), vld1q_u8(BIT)), U8(w)); }
IN k_old2(void) { int8x16x4_t l = vld1q_s8_x4(tab); for (int t = 0; t < N; t++) { int32x4_t s = vdupq_n_s32(0); for (int j = 0; j < 128; j += 16) { uint8x16_t i = vorrq_u8(win(old + t * 17 + j / 8), plane(oldu + t * 16 + j / 8, 32)); s = vdotq_s32(s, vqtbl4q_s8(l, i), vld1q_s8(q + j)); } out[t] = vaddvq_s32(s); } }
IN k_old3(void) { int8x16x4_t l = vld1q_s8_x4(tab), h = vld1q_s8_x4(tab + 64); for (int t = 0; t < N; t++) { int32x4_t s = vdupq_n_s32(0); for (int j = 0; j < 128; j += 16) { uint8x16_t i = vorrq_u8(vorrq_u8(win(old + t * 17 + j / 8), plane(oldu + t * 16 + j / 8, 32)), plane(oldv + t * 16 + j / 8, 64)); s = vdotq_s32(s, vqtbx4q_s8(vqtbl4q_s8(l, i), h, vsubq_u8(i, U8(64))), vld1q_s8(q + j)); } out[t] = vaddvq_s32(s); } }
// Direct scoring A: 16 Keys interleaved byte by byte (same 36 bytes, transposed), one table of 16 (or 32) products (q[t] * level + 128) >> 8 per value,
// 16-bit sums. Complete format, but the products are rounded to 8 bits. The tables are built inside, once per 2048 Keys.
static int8_t L[128][16], X[19][32];
static void products(void) { for (int t = 0; t < 128; t++) for (int i = 0; i < 16; i++) L[t][i] = (q[t] * T2.base[i] + 128) >> 8; for (int t = 0; t < 19; t++) for (int i = 0; i < 32; i++) X[t][i] = (q[109 + t] * T2.more[i] + 128) >> 8; }
IN k_lut16(void) {
  products();
  for (int b = 0; b < N; b += 16) {
    const uint8_t *p = ft2t + b * 36; int16x8_t lo = vdupq_n_s16(0), hi = lo; uint8x16_t w[5], m = U8(15);  // w[k - 1]: the byte k lanes earlier
    for (int k = 1; k < 6; k++) w[k - 1] = vbslq_u8(U8(1), vtstq_u8(vld1q_u8(p + 512), U8(1 << (5 - k))), vshlq_n_u8(vld1q_u8(p + 16 * (32 - k)), 2));
    for (int a = 0; a < 32; a++) {
      uint8x16_t v = vld1q_u8(p + 16 * a), x = veorq_u8(w[0], w[1]), y = vbcaxq_u8(v, veorq_u8(w[1], w[4]), U8(0xAA));
      x = vbslq_u8(U8(0x55), w[2], vaddq_u8(x, x));
      uint8x16_t e = vbslq_u8(U8(0x33), y, vshlq_n_u8(x, 2)), o = vbslq_u8(U8(0x33), vshrq_n_u8(y, 2), x), i = vshrq_n_u8(o, 4);
      w[4] = w[3]; w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = v;
      int8x16_t z = a < 13 ? vqtbl1q_s8(vld1q_s8(L[96 + a]), i) : vqtbl2q_s8(vld1q_s8_x2(X[a - 13]), vbslq_u8(U8(16), vtstq_u8(vld1q_u8(p + 512 + 16 * ((a + 96 - 104) >> 3 & 3)), U8(1 << (a & 7))), i));
      int8x16_t s = vaddq_s8(vqtbl1q_s8(vld1q_s8(L[a]), vandq_u8(e, m)), vqtbl1q_s8(vld1q_s8(L[32 + a]), vandq_u8(o, m)));   // |product| < 64, so two fit
      int8x16_t r = vaddq_s8(vqtbl1q_s8(vld1q_s8(L[64 + a]), vshrq_n_u8(e, 4)), z);
      lo = vaddw_s8(vaddw_s8(lo, vget_low_s8(s)), vget_low_s8(r)); hi = vaddw_high_s8(vaddw_high_s8(hi, s), r);
    }
    vst1q_s32(out + b, vmovl_s16(vget_low_s16(lo))); vst1q_s32(out + b + 4, vmovl_high_s16(lo)); vst1q_s32(out + b + 8, vmovl_s16(vget_low_s16(hi))); vst1q_s32(out + b + 12, vmovl_high_s16(hi));
  }
}
// Direct scoring B, exact: field pair (f, f + 1) of lanes a, a + 1 ... needs the windows of 2 neighbours = 2 own symbols + 5 older coded bits = 9 stored bits.
// One 512-entry table per pair of neighbouring values: 64 lookups per Key, 128 KB of tables per Query.
static int32_t P2[64][512];
IN k_lut512(void) {
  for (int g = 0; g < 64; g++) for (int w = 0; w < 512; w++) {  // w = c[t-5..t+1] (7 bits, oldest lowest), u0[t], u0[t+1]
    int c = w & 127, s = 0; for (int h = 0; h < 2; h++) { int d = c >> h, i = ((d >> 5 ^ d >> 3 ^ d) & 1) + 2 * (w >> (7 + h) & 1) + 4 * (d >> 2 & 1) + 8 * ((d >> 4 ^ d >> 3) & 1); s += T2.base[i] * q[2 * g + h]; } P2[g][w] = s; }
  for (int t = 0; t < N; t++) { const uint8_t *p = ft2 + 36 * t; int s = 0; uint64_t cz[2] = {0, 0}, uz[2] = {0, 0}; int z = p[32] & 31;
    for (int f = 0; f < 4; f++) { uint64_t x = 0, y = 0; for (int h = 0; h < 4; h++) { uint64_t v; memcpy(&v, p + 8 * h, 8); v >>= 2 * f; x |= (((v & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56) << 8 * h; y |= ((((v >> 1) & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56) << 8 * h; } cz[f >> 1] |= x << 32 * (f & 1); uz[f >> 1] |= y << 32 * (f & 1); }
    __uint128_t c = ((__uint128_t)cz[1] << 64 | cz[0]), u = ((__uint128_t)uz[1] << 64 | uz[0]);
    for (int g = 0; g < 64; g++) s += P2[g][(g < 3 ? z >> 2 * g : 0) | (unsigned)((g < 3 ? c << (5 - 2 * g) : c >> (2 * g - 5)) & 127) | (unsigned)(u >> 2 * g & 3) << 7];
    out[t] = s; }
}
static struct { const char *name; void (*f)(void); } K[] = {{"plain2", k_p2}, {"plain3", k_p3}, {"plain4", k_p4}, {"plain4_table", k_p4t}, {"ft2", k_ft2}, {"ft3", k_ft3}, {"ft2_15bit", k_ft2x2}, {"old_trellis2", k_old2}, {"old_trellis3", k_old3}, {"lut16_ft2", k_lut16}, {"lut512_ft2", k_lut512}, {"plain4_float_engine", k_p4f}, {"ft2_float", k_ft2f}, {"plain4_values", k_p4v}, {"ft2_values", k_ft2v}};
enum { NK = sizeof K / sizeof *K };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
#define RND(a) for (size_t i = 0; i < sizeof a; i++) ((uint8_t *)&a)[i] = random() >> 7
static void fail(const char *w, int t) { printf("WRONG %s vector %d\n", w, t); exit(1); }
static void check(void) {
  int8_t l[128];
  for (int round = 0; round < 50; round++) {
    RND(ft2); RND(ft3); RND(q); RND(ql); RND(T2); RND(T3); RND(wt); for (int i = 0; i < N; i++) wt[i] &= 127; for (int i = 0; i < 128; i++) { ql[i] &= 127; if (q[i] == -128) q[i] = 1; qf[i] = q[i]; }
    k_ft2(); for (int t = 0; t < N; t++) { decode_scalar(ft2 + 36 * t, 2, &T2, l); int s = 0; for (int j = 0; j < 128; j++) s += l[j] * q[j]; if (s != out[t]) fail("ft2", t); }
    k_ft3(); for (int t = 0; t < N; t++) { decode_scalar(ft3 + 52 * t, 3, &T3, l); int s = 0; for (int j = 0; j < 128; j++) s += l[j] * q[j]; if (s != out[t]) fail("ft3", t); }
    k_ft2x2(); k_ft2f(); for (int t = 0; t < N; t++) { decode_scalar(ft2 + 36 * t, 2, &T2, l); int s = 0, f = 0; for (int j = 0; j < 128; j++) s += l[j] * (q[j] * 128 + ql[j]), f += l[j] * q[j]; if (s != out[t]) fail("ft2 15 bit", t); if (fout[t] != f) fail("ft2 float", t); }
    static Tables one; int8_t id[128]; for (int i = 0; i < 16; i++) one.base[i] = i; for (int i = 0; i < 32; i++) one.more[i] = i;
    for (int t = 0; t < N; t++) for (int a = 0; a < 36; a++) ft2t[(t / 16 * 36 + a) * 16 + t % 16] = ft2[36 * t + a];
    k_lut16(); for (int t = 0; t < N; t++) { decode_scalar(ft2 + 36 * t, 2, &one, id); int s = 0; for (int j = 0; j < 128; j++) s += j < 109 ? L[j][id[j]] : X[j - 109][id[j]]; if (s != out[t]) fail("lut16", t); }
    int32_t sum[128] = {0}; k_ft2v(); for (int t = 0; t < N; t++) { decode_scalar(ft2 + 36 * t, 2, &T2, l); for (int j = 0; j < 128; j++) sum[j] += l[j] * wt[t]; } if (memcmp(sum, acc, sizeof acc)) fail("ft2 Values", 0);
    // decode_neon value by value
    int8x16x4_t b2 = {{vld1q_s8(T2.base), vld1q_s8(T2.base + 16)}}, m2 = vld1q_s8_x4(T2.more), b3 = {{vld1q_s8(T3.base), vld1q_s8(T3.base + 16)}}, m3 = vld1q_s8_x4(T3.more); int8x16_t v[8];
    for (int t = 0; t < N; t++) { decode_scalar(ft2 + 36 * t, 2, &T2, l); decode_neon(ft2 + 36 * t, 2, &b2, &m2, v); if (memcmp(l, v, 128)) fail("levels 2", t); decode_scalar(ft3 + 52 * t, 3, &T3, l); decode_neon(ft3 + 52 * t, 3, &b3, &m3, v); if (memcmp(l, v, 128)) fail("levels 3", t); }
    // the exact lookup scorer against the scalar levels when the extra bits are zero and the two tables agree
    for (int t = 0; t < N; t++) ft2[36 * t + 32] &= 31, memset(ft2 + 36 * t + 33, 0, 2); memcpy(T2.more, T2.base, 16); k_ft2(); memcpy(ref, out, sizeof out); k_lut512(); if (memcmp(ref, out, sizeof out)) fail("lut512", 0);
  }
  printf("NEON equals the scalar reference on %d random vectors per width, levels and dot products; float and 15-bit Query and both lookup scorers agree\n", 50 * N);
}
int main(int c, char **v) {
  srandom(1); if (c > 1 && !strcmp(v[1], "check")) { check(); return 0; }
  RND(ft2); RND(ft3); RND(p4); RND(p2); RND(p3); RND(ft2t); RND(old); RND(oldu); RND(oldv); RND(q); RND(ql); RND(tab); RND(T2); RND(T3); RND(wt); for (int i = 0; i < N; i++) wt[i] &= 127; for (int i = 0; i < 128; i++) qf[i] = q[i];
  if (c > 2) { for (int k = 0; k < NK; k++) if (!strcmp(v[1], K[k].name)) for (int r = atoi(v[2]); r--;) K[k].f(); return 0; }
  int R = 15; double load[3]; getloadavg(load, 3); printf("{\"load_average\": [%.2f, %.2f, %.2f], \"keys\": %d, \"unit\": \"ns per Key of 128 values\", \"samples\": {", load[0], load[1], load[2], N);
  static double s[NK][64]; for (int r = 0; r < R; r++) for (int k = 0; k < NK; k++) { K[k].f(); double a = now(); for (int i = 0; i < 200; i++) K[k].f(); s[k][r] = (now() - a) / 200 / N; }
  for (int k = 0; k < NK; k++) { printf("%s\"%s\": [", k ? ", " : "", K[k].name); for (int r = 0; r < R; r++) printf("%s%.3f", r ? ", " : "", s[k][r]); printf("]"); }
  getloadavg(load, 3); printf("}, \"load_average_after\": [%.2f, %.2f, %.2f]}\n", load[0], load[1], load[2]);
}
// for ctypes
void ft_decode(const uint8_t *p, int B, const int8_t *base, const int8_t *more, int8_t *o, int neon) {
  Tables T; memcpy(T.base, base, 32); memcpy(T.more, more, 64); int8x16x4_t b = {{vld1q_s8(T.base), vld1q_s8(T.base + 16)}}, m = vld1q_s8_x4(T.more); int8x16_t l[8];
  if (!neon) decode_scalar(p, B, &T, o); else { if (B == 2) decode_neon(p, 2, &b, &m, l); else decode_neon(p, 3, &b, &m, l); memcpy(o, l, 128); }
}
