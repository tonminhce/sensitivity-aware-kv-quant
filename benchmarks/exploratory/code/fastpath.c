// Trellis search on the CPU: trellis.best_path (R = NULL) and best_path_weighted (R lower triangular, error |R (z - y)|^2), any d <= 128.
// clang -O3 -mcpu=native -shared -o fastpath.dylib fastpath.c
#include <stdint.h>
#include <string.h>
#define D 128
#define MS 64
// z [n][d]; R [d][d] of row r at R + (r / share) * d * d; g[j]: weight per element (NULL: 1); tab[b]: levels [S << b]; at [n][d]: (state << b) | symbol
void encode(const float *z, int n, int d, const float *R, int share, const float *g, const float *const *tab, const int32_t *w, int m, int32_t *at) {
  const int S = 1 << m;
  static _Thread_local float fa[MS][D], fb[MS][D], col[D][D];
  static _Thread_local uint8_t back[D][MS], sym[D][2 * MS];
  float d2[D];
  for (int j = 0; j < d; j++) d2[j] = g ? g[j] : 1;
  for (int r = 0; r < n; r++, z += d, at += d) {
    float cost[MS] = {0}, (*f)[D] = fa, (*h)[D] = fb;
    if (R) {
      memset(fa, 0, sizeof fa);
      if (r % share == 0) {
        const float *q = R + (long)(r / share) * d * d;
        for (int i = 0; i < d; i++) { float p = 1 / q[i * d + i]; d2[i] = q[i * d + i] * q[i * d + i]; for (int j = 0; j < i; j++) col[j][i] = q[i * d + j] * p; }
      }
    }
    for (int j = 0; j < d; j++) {
      const int b = w[j], U = 1 << (b - 1);
      const float *t = tab[b];
      float e[2 * MS], y[2 * MS], nc[MS];
      for (int s = 0; s < S; s++) {
        float x = z[j] + (R ? f[s][j] : 0);
        for (int c = 0; c < 2; c++) {
          float best = 1e30f; int k = 0;
          for (int q = 0; q < U; q++) { float v = x - t[(s << b) + 2 * q + c]; v *= v; if (v < best) best = v, k = q; }
          e[2 * s + c] = cost[s] + best * d2[j]; sym[j][2 * s + c] = k; y[2 * s + c] = t[(s << b) + 2 * k + c];
        }
      }
      for (int s = 0; s < S; s++) {
        int o = e[s + S] < e[s] ? s + S : s;
        nc[s] = e[o]; back[j][s] = o >> m;
        if (R) {
          const float *a = f[o >> 1], *c = col[j]; float *q = h[s], err = z[j] - y[o];
          for (int i = j + 1; i < d; i++) q[i] = a[i] + err * c[i];
        }
      }
      memcpy(cost, nc, sizeof cost);
      float (*sw)[D] = f; f = h; h = sw;
    }
    int s = 0;
    for (int i = 1; i < S; i++) if (cost[i] < cost[s]) s = i;
    for (int j = d - 1; j >= 0; j--) {
      int full = (back[j][s] << m) + s, k = sym[j][full];
      s = full >> 1;
      at[j] = (s << w[j]) + 2 * k + (full & 1);
    }
  }
}
