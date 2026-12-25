// Weighted 16-state trellis (same search as trellis.best_path_weighted + compact) with one weight matrix per Key.
#include <math.h>
#include <string.h>
#define D 128
#define S 16
static float R[D][D], U[D][D];
static void factor(const float *W, float lam) { // lower R with R'R = W/meandiag + lam I ; U[j][k] = R[k][j]/R[k][k]
  static float A[D][D]; double tr = 0; for (int i = 0; i < D; i++) tr += W[i * D + i];
  float g = (float)(D / tr);
  for (int i = 0; i < D * D; i++) ((float *)A)[i] = W[i] * g;
  for (int i = 0; i < D; i++) A[i][i] += lam;
  memset(R, 0, sizeof R);
  for (int k = D - 1; k >= 0; k--) {
    float p = sqrtf(A[k][k] > 1e-9f ? A[k][k] : 1e-9f), ip = 1 / p;
    for (int j = 0; j < k; j++) R[k][j] = A[k][j] * ip;
    R[k][k] = p;
    for (int i = 0; i < k; i++) { float f = R[k][i]; for (int j = 0; j <= i; j++) A[i][j] -= f * R[k][j]; }
  }
  for (int k = 0; k < D; k++) for (int j = 0; j < k; j++) U[j][k] = R[k][j] / R[k][k];
}
static float log8_(float s) { return exp2f(rintf(log2f(s) * 16) / 16); }
static void mulR(const float *y, float *o) { for (int k = 0; k < D; k++) { float a = 0; for (int j = 0; j <= k; j++) a += R[k][j] * y[j]; o[k] = a; } }
// x[n][D] -> out[n][D]; idx[i] = weight of row i; tab0/tab1 = level tables of bits / bits+1, [S << b]
void encode(int n, const float *x, const float *W, const int *idx, float lam, int bits, int extra, const float *tab0, const float *tab1, float *out) {
  static float fa[S][D], fb[S][D]; static unsigned char old[D][S], sym[D][S * 2]; int last = -1;
  for (int i = 0; i < n; i++) {
    const float *v = x + i * D; float *y = out + i * D;
    if (idx[i] != last) factor(W + (long)idx[i] * D * D, lam), last = idx[i];
    double e2 = 0; for (int j = 0; j < D; j++) e2 += v[j] * v[j];
    float s = sqrtf((float)(e2 / D)); s = log8_(s == 0 ? 1 : s);
    float cost[S] = {0}, (*f)[D] = fa, (*g)[D] = fb; memset(fa, 0, sizeof fa);
    for (int j = 0; j < D; j++) {
      int b = j < D - extra ? bits : bits + 1, nu = 1 << (b - 1); const float *t = j < D - extra ? tab0 : tab1;
      float d2 = R[j][j] * R[j][j], c2[S * 2], er[S * 2], zj = v[j] / s;
      for (int st = 0; st < S; st++) { float gap = zj + f[st][j];
        for (int p = 0; p < 2; p++) { float be = 1e30f; int bu = 0; const float *tt = t + (st << b) + p;
          for (int u = 0; u < nu; u++) { float q = gap - tt[2 * u]; q *= q; if (q < be) be = q, bu = u; }
          sym[j][st * 2 + p] = bu; c2[st * 2 + p] = cost[st] + be * d2; er[st * 2 + p] = zj - tt[2 * bu]; } }
      for (int ns = 0; ns < S; ns++) { int o = c2[ns + S] < c2[ns], full = o * S + ns, st = full >> 1; old[j][ns] = o; cost[ns] = c2[full];
        float e = er[full]; for (int k = j + 1; k < D; k++) g[ns][k] = f[st][k] + e * U[j][k]; }
      void *h = f; f = g; g = h;
    }
    int st = 0; for (int k = 1; k < S; k++) if (cost[k] < cost[st]) st = k;
    for (int j = D - 1; j >= 0; j--) { int full = old[j][st] * S + st, b = j < D - extra ? bits : bits + 1; const float *t = j < D - extra ? tab0 : tab1;
      st = full >> 1; y[j] = t[(st << b) + 2 * sym[j][full] + (full & 1)]; }
    float a[D], b[D]; mulR(y, a); mulR(v, b); double num = 0, den = 0; for (int j = 0; j < D; j++) num += a[j] * b[j], den += a[j] * a[j];
    float c = num > 0 ? log8_((float)(num / den)) : 0; for (int j = 0; j < D; j++) y[j] *= c;
  }
}
