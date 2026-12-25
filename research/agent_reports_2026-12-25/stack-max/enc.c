// Weighted 16-state trellis search, same decisions as trellis.best_path_weighted. z: [n,d]; root: lower triangular [d,d];
// w[j]: bits of element j (0 = not stored); tab[b]: [16][1<<(b-1)][2] levels. Writes the chosen levels to y.
// cc -O3 -ffast-math -mcpu=native -shared -o enc.so enc.c
#include <string.h>
#define S 16
void encode(const float *z, int n, int d, const float *root, const int *w, const float *const *tab, float *y) {
  static float fed[2][S][512], U[512][512], val[512][S];
  static unsigned char back[512][S];
  float g2[512], ct[8][2][64][S];
  for (int j = 0; j < d; j++) {
    g2[j] = root[j * d + j] * root[j * d + j];
    for (int i = j; i < d; i++) U[j][i] = root[i * d + j] / root[i * d + i];
  }
  for (int b = 1; b < 8; b++) if (tab[b]) for (int c = 0; c < 2; c++) for (int u = 0; u < 1 << (b - 1); u++) for (int s = 0; s < S; s++)
    ct[b][c][u][s] = tab[b][(s << b) + 2 * u + c];
  for (int v = 0; v < n; v++, z += d, y += d) {
    float cost[S] = {0};
    int cur = 0;
    memset(fed[0], 0, sizeof fed[0]);
    for (int j = 0; j < d; j++) {
      float nc[S], t[S];
      const float *u = U[j];
      for (int s = 0; s < S; s++) t[s] = z[j] + fed[cur][s][j];
      if (!w[j]) {
        for (int s = 0; s < S; s++) {
          cost[s] += g2[j] * t[s] * t[s]; val[j][s] = 0; back[j][s] = s;
          float *f = fed[cur][s];
          for (int i = j + 1; i < d; i++) f[i] += z[j] * u[i];
        }
        continue;
      }
      float e[2][S], l[2][S];
      int m = 1 << (w[j] - 1);
      for (int c = 0; c < 2; c++) {
        for (int s = 0; s < S; s++) e[c][s] = 1e30f, l[c][s] = 0;
        for (int k = 0; k < m; k++) for (int s = 0; s < S; s++) {
          float q = ct[w[j]][c][k][s], r = t[s] - q, x = r * r;
          int less = x < e[c][s];
          l[c][s] = less ? q : l[c][s]; e[c][s] = less ? x : e[c][s];
        }
      }
      for (int s = 0; s < S; s++) {
        int c = s & 1, p = s >> 1, q = p + 8;
        float a = cost[p] + g2[j] * e[c][p], b = cost[q] + g2[j] * e[c][q];
        int o = b < a ? q : p;
        nc[s] = b < a ? b : a; back[j][s] = o; val[j][s] = l[c][o];
        float r = z[j] - l[c][o], *f = fed[!cur][s], *g = fed[cur][o];
        for (int i = j + 1; i < d; i++) f[i] = g[i] + r * u[i];
      }
      memcpy(cost, nc, sizeof cost); cur = !cur;
    }
    int s = 0;
    for (int i = 1; i < S; i++) if (cost[i] < cost[s]) s = i;
    for (int j = d - 1; j >= 0; j--) { y[j] = val[j][s]; s = back[j][s]; }
  }
}
