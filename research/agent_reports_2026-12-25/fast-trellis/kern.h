// Read side of the window trellis `ft`: stored bytes -> int8 levels -> dot product with an int8 Query (128 values).
//
// 32 states. Stored vector, B = 2: 36 bytes = 32 pairs + 3 top + 1 scale. B = 3: 52 bytes = 32 pairs + 16 mid + 3 top + 1 scale.
//   Value t = 32 f + a (f = 0..3, a = 0..31) has its coded bit c in bit 2f and its lowest free bit u0 in bit 2f + 1 of pairs[a].
//   B = 3: u1 is bit 2 f + (a >> 4) of mid[a & 15].   Values 109..127 have one free bit more, bit (t - 104) of top.
//   Bits 0..4 of top are the start state c[-5]..c[-1].
//     index = (c[t]^c[t-2]^c[t-5]) + 2 u0 + 4 c[t-3] + 8 (c[t-1]^c[t-2]) + 16 u1 + 32 u2,   level = table[index]
//   16 entries at 2 bits, 32 at 3 bits, 64 at 4 bits. Every value is read from 5 neighbouring coded bits and its own free bits.
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
typedef struct { int8_t base[32], more[64]; } Tables;  // base: the 109 values of B bits; more: the 19 values of B + 1 bits
#define SIZE(B) ((B) == 2 ? 36 : 52)

static void decode_scalar(const uint8_t *p, int B, const Tables *T, int8_t *out) {
  uint8_t c[133], *k = c + 5; const uint8_t *top = p + (B == 3 ? 48 : 32);
  for (int t = 0; t < 5; t++) c[t] = top[0] >> t & 1;
  for (int t = 0; t < 128; t++) k[t] = p[t & 31] >> 2 * (t >> 5) & 1;
  for (int t = 0; t < 128; t++) {
    int f = t >> 5, a = t & 31, more = t >= 109;
    int i = (k[t] ^ k[t - 2] ^ k[t - 5]) + 2 * (p[a] >> (2 * f + 1) & 1) + 4 * k[t - 3] + 8 * (k[t - 1] ^ k[t - 2]);
    if (B == 3) i += 16 * (p[32 + (a & 15)] >> (2 * f + (a >> 4)) & 1);
    if (more) i += (B == 3 ? 32 : 16) * (top[(t - 104) >> 3] >> ((t - 104) & 7) & 1);
    out[t] = (more ? T->more : T->base)[i];
  }
}

#define U8(x) vdupq_n_u8(x)
static const uint8_t BIT[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
static const uint8_t START[16] = {[11] = 1, 2, 4, 8, 16}, LAST[16] = {[13] = 32, 64, 128};
static const uint8_t TWO[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
// v: 16 bytes of pairs, w: the 16 bytes before them. Two vectors of 4-bit indices: fields 0 and 2, fields 1 and 3.
static inline __attribute__((always_inline)) void nibbles(uint8x16_t w, uint8x16_t v, uint8x16_t *e, uint8x16_t *o) {
  uint8x16_t p1 = vextq_u8(w, v, 15), p2 = vextq_u8(w, v, 14), p3 = vextq_u8(w, v, 13), p5 = vextq_u8(w, v, 11), x = veorq_u8(p1, p2);
  uint8x16_t y = vbcaxq_u8(v, veorq_u8(p2, p5), U8(0xAA));    // field = c[t]^c[t-2]^c[t-5], u0
  x = vbslq_u8(U8(0x55), p3, vaddq_u8(x, x));                 // field = c[t-3], c[t-1]^c[t-2]
  *e = vbslq_u8(U8(0x33), y, vshlq_n_u8(x, 2));
  *o = vbslq_u8(U8(0x33), vshrq_n_u8(y, 2), x);
}
// The 128 levels in the order f = 0 lanes 0..31, f = 1, ...
static inline __attribute__((always_inline)) void decode_neon(const uint8_t *p, const int B, const int8x16x4_t *tb, const int8x16x4_t *tm, int8x16_t *l) {
  uint8x16_t v0 = vld1q_u8(p), v1 = vld1q_u8(p + 16), e[2], o[2], i[8], m = U8(15);
  const uint8_t *q = p + (B == 3 ? 48 : 32);
  uint8x16_t top = vld1q_dup_u8(q);
  nibbles(vbslq_u8(U8(1), vtstq_u8(top, vld1q_u8(START)), vshlq_n_u8(v1, 2)), v0, e, o);
  nibbles(v0, v1, e + 1, o + 1);
  for (int a = 0; a < 2; a++) i[a] = vandq_u8(e[a], m), i[2 + a] = vandq_u8(o[a], m), i[4 + a] = vshrq_n_u8(e[a], 4), i[6 + a] = vshrq_n_u8(o[a], 4);
  if (B == 3) {
    uint8x16_t u = vld1q_u8(p + 32), k = U8(16);
    i[0] = vbslq_u8(k, vshlq_n_u8(u, 4), i[0]); i[1] = vbslq_u8(k, vshlq_n_u8(u, 3), i[1]); i[2] = vbslq_u8(k, vshlq_n_u8(u, 2), i[2]); i[3] = vbslq_u8(k, vaddq_u8(u, u), i[3]);
    i[4] = vbslq_u8(k, u, i[4]); i[5] = vbslq_u8(k, vshrq_n_u8(u, 1), i[5]); i[6] = vbslq_u8(k, vshrq_n_u8(u, 2), i[6]); i[7] = vbslq_u8(k, vshrq_n_u8(u, 3), i[7]);
  }
  uint8x16_t bit = vld1q_u8(BIT), k = U8(B == 3 ? 32 : 16), hi = vreinterpretq_u8_u16(vld1q_dup_u16((const uint16_t *)(q + 1)));
  uint8x16_t j6 = vbslq_u8(k, vtstq_u8(top, vld1q_u8(LAST)), i[6]), j7 = vbslq_u8(k, vtstq_u8(vqtbl1q_u8(hi, vld1q_u8(TWO)), bit), i[7]);
  uint8x16_t more = vextq_u8(U8(0), U8(255), 3);
  if (B == 2) {
    int8x16x2_t two = {{tm->val[0], tm->val[1]}};
    for (int a = 0; a < 6; a++) l[a] = vqtbl1q_s8(tb->val[0], i[a]);
    l[6] = vbslq_s8(more, vqtbl2q_s8(two, j6), vqtbl1q_s8(tb->val[0], i[6]));
    l[7] = vqtbl2q_s8(two, j7);
  } else {
    int8x16x2_t two = {{tb->val[0], tb->val[1]}};
    for (int a = 0; a < 6; a++) l[a] = vqtbl2q_s8(two, i[a]);
    l[6] = vbslq_s8(more, vqtbl4q_s8(*tm, j6), vqtbl2q_s8(two, i[6]));
    l[7] = vqtbl4q_s8(*tm, j7);
  }
}
