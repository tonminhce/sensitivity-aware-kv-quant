// 16-state trellis search of trellis.py (best_path, best_path_weighted) plus the one-byte scale of compact().
#include <math.h>
#include <string.h>
static float log8f_(float s) { return exp2f(rintf(log2f(s) * 16) / 16); }
// R: lower triangular root, row major, or NULL; t0,t1: level tables of bits and bits+1 (16 << (b-1) << 1 floats)
static void one(int d, int bits, const float *R, const float *t0, const float *t1, const float *v, float *y) {
  enum { S = 16, X = 20 };
  static __thread float fed[2][S][256], U[256][256]; static __thread const float *lastR;
  static __thread unsigned char back[256][S]; static __thread float lev[256][S];
  if (R) { for (int j = 0; j < d; j++) for (int l = j; l < d; l++) U[j][l] = R[l * d + j] / R[l * d + l]; lastR = R; }
  float s = 0; for (int j = 0; j < d; j++) s += v[j] * v[j];
  s = sqrtf(s / d); s = log8f_(s == 0 ? 1 : s);
  float z[256], cost[S] = {0}; for (int j = 0; j < d; j++) z[j] = v[j] / s;
  int cur = 0; if (R) memset(fed[0], 0, sizeof fed[0]);
  for (int j = 0; j < d; j++) {
    int b = j < d - X ? bits : bits + 1, half = 1 << (b - 1); const float *t = b == bits ? t0 : t1;
    float w = R ? R[j * d + j] * R[j * d + j] : 1, e[S][2], q[S][2], nc[S];
    for (int st = 0; st < S; st++) {
      float g = z[j] + (R ? fed[cur][st][j] : 0); const float *r = t + ((long)st << b);
      for (int u = 0; u < 2; u++) {
        float be = 1e30f, bq = 0;
        for (int k = 0; k < half; k++) { float x = g - r[2 * k + u]; x *= x; if (x < be) { be = x; bq = r[2 * k + u]; } }
        e[st][u] = cost[st] + be * w; q[st][u] = bq;
      }
    }
    for (int n = 0; n < S; n++) {
      int a = n >> 1, c = a | 8, u = n & 1, o = e[c][u] < e[a][u] ? c : a;
      nc[n] = e[o][u]; back[j][n] = o; lev[j][n] = q[o][u];
      if (R) { float er = z[j] - q[o][u]; const float *f = fed[cur][o], *uu = U[j]; float *g = fed[1 - cur][n]; for (int l = j + 1; l < d; l++) g[l] = f[l] + er * uu[l]; }
    }
    memcpy(cost, nc, sizeof nc); cur = 1 - cur;
  }
  int n = 0; for (int i = 1; i < S; i++) if (cost[i] < cost[n]) n = i;
  for (int j = d - 1; j >= 0; j--) { y[j] = lev[j][n]; n = back[j][n]; }
  float num = 0, den = 0;
  if (R) for (int i = 0; i < d; i++) { float a = 0, b = 0; for (int j = 0; j <= i; j++) { a += R[i * d + j] * y[j]; b += R[i * d + j] * v[j]; } num += a * b; den += a * a; }
  else for (int j = 0; j < d; j++) { num += y[j] * v[j]; den += y[j] * y[j]; }
  float g = num > 0 ? log8f_(num / den) : 0;
  for (int j = 0; j < d; j++) y[j] *= g;
}
void reset(void) { }
// n vectors; vector i uses R + (i * rstep) d*d if rstep, all in order
void code(int n, int d, int bits, const float *R, int per, const float *t0, const float *t1, const float *v, float *y) {
  for (int i = 0; i < n; i++) one(d, bits, R ? R + (long)(i / per) * d * d : 0, t0, t1, v + i * d, y + i * d);
}
// Tokens in order. Target of token t: x_t + clip(C_t - sum_{s<t} Q_ts y_s) - (later heads) B_h e_{<h}. Arrays [heads][T][...]; token 0 is exact.
void feed(int H, int T, int d, int bits, const float *R, const float *B, const float *t0, const float *t1, const float *x, const float *C, const float *Q, const float *cap, float *y) {
  float e[16 * 256], c[256];
  for (int h = 0; h < H; h++) memcpy(y + (long)h * T * d, x + (long)h * T * d, 4 * d);
  for (int t = 1; t < T; t++) for (int h = 0; h < H; h++) {
    const float *xt = x + ((long)h * T + t) * d, *q = Q ? Q + ((long)h * T + t) * T : 0; float *yh = y + (long)h * T * d;
    for (int j = 0; j < d; j++) c[j] = Q ? C[((long)h * T + t) * d + j] : 0;
    if (Q) for (int s = 0; s < t; s++) { float w = q[s]; const float *ys = yh + (long)s * d; for (int j = 0; j < d; j++) c[j] -= w * ys[j]; }
    if (Q) { float n = 0, m = 0; for (int j = 0; j < d; j++) { n += c[j] * c[j]; m += xt[j] * xt[j]; } float l = cap[h] * sqrtf(m); n = sqrtf(n); if (n > l) for (int j = 0; j < d; j++) c[j] *= l / n; }
    if (B && h) for (int i = 0; i < d; i++) { const float *b = B + ((long)h * d + i) * H * d; float a = 0; for (int j = 0; j < h * d; j++) a += b[j] * e[j]; c[i] -= a; }
    for (int j = 0; j < d; j++) c[j] += xt[j];
    one(d, bits, R ? R + (long)h * d * d : 0, t0, t1, c, yh + (long)t * d);
    for (int j = 0; j < d; j++) e[h * d + j] = yh[(long)t * d + j] - xt[j];
  }
}
