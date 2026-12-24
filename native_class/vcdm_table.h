/* Cosmic Levity v6.0 (Type-II Minimally Modified Gravity / VCDM)
   CLASS v3.3.3 Perturbation Engine Header.

   Zero extra ODE states; exact GR gravitons (c_T = 1, zero friction shift).
   Supports:
     - VCDM_PERT_MODE=0: Smooth dark sector (standard GR metric eqs on v6.0 background)
     - VCDM_PERT_MODE=1: Exact Type-II VCDM synchronous-gauge metric equations (Eq. 13):
         f_vcdm = -3 * S_de / (3 * S_ord + 2 * k^2)
         h'_VCDM     = h'_GR * (1 - f_vcdm)
         eta'_VCDM   = eta'_GR + (1/6) * f_vcdm * h'_GR
         alpha_VCDM  = alpha_GR   (EXACT)
         alpha'_VCDM = alpha'_GR  (EXACT)
       where S_ord = 3 a^2 (rho_ord + p_ord), S_de = 3 a^2 (rho_de + p_de) in CLASS units.
*/
#ifndef VCDM_TABLE_H
#define VCDM_TABLE_H

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  int     ready;
  int     n_grid;
  double  N_min;
  double  dN;
  int     pert_mode;  /* 0 = smooth GR, 1 = exact Type-II VCDM */
  double *spl[2];     /* 0: rho_de, 1: p_de (each (n_grid+1)*2 pairs: val, dval/dN) */
} VcdmTable;

static VcdmTable g_vcdm = {0};
static pthread_once_t g_vcdm_once = PTHREAD_ONCE_INIT;

static void vcdm_table_init(void) {
  const char *path = getenv("VCDM_BIND_TABLE");
  if (!path || !path[0]) path = getenv("V86_BIND_TABLE");
  if (!path || !path[0]) return;
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    fprintf(stderr, "ERROR [vcdm]: cannot open table=%s\n", path);
    abort();
  }
  double hdr[8];
  if (fread(hdr, sizeof(double), 8, fp) != 8) {
    fprintf(stderr, "ERROR [vcdm]: short header in %s\n", path);
    abort();
  }
  g_vcdm.n_grid    = (int)llround(hdr[0]);
  g_vcdm.N_min     = hdr[1];
  g_vcdm.dN        = hdr[2];
  g_vcdm.pert_mode = (int)llround(hdr[3]);

  const char *epm = getenv("VCDM_PERT_MODE");
  if (!epm || !epm[0]) epm = getenv("V86_PERT_MODE");
  if (epm && epm[0]) {
    g_vcdm.pert_mode = atoi(epm);
  }
  if (g_vcdm.n_grid < 8 || (g_vcdm.pert_mode != 0 && g_vcdm.pert_mode != 1)) {
    fprintf(stderr, "ERROR [vcdm]: invalid header n_grid=%d pert_mode=%d\n",
            g_vcdm.n_grid, g_vcdm.pert_mode);
    abort();
  }
  size_t n_ch = (size_t)(g_vcdm.n_grid + 1) * 2;
  for (int k = 0; k < 2; ++k) {
    g_vcdm.spl[k] = (double *)calloc(n_ch, sizeof(double));
    if (!g_vcdm.spl[k] || fread(g_vcdm.spl[k], sizeof(double), n_ch, fp) != n_ch) {
      fprintf(stderr, "ERROR [vcdm]: short spline block %d in %s\n", k, path);
      abort();
    }
  }
  fclose(fp);
  g_vcdm.ready = 1;
}

static inline void vcdm_ensure_init(void) { pthread_once(&g_vcdm_once, vcdm_table_init); }
static inline int  vcdm_enabled(void)     { vcdm_ensure_init(); return g_vcdm.ready; }
static inline int  vcdm_pert_mode(void)   { vcdm_ensure_init(); return g_vcdm.ready ? g_vcdm.pert_mode : 0; }

static inline void vcdm_hermite(const double *arr, int ip, double tp, double dN,
                                double *val, double *dval_dN) {
  const double *s = arr + (size_t)ip * 2;
  double d  = s[2] - s[0];
  double c2 = 3.0 * d - dN * (2.0 * s[1] + s[3]);
  double c3 = -2.0 * d + dN * (s[1] + s[3]);
  if (val)     *val     = s[0] + tp * (dN * s[1] + tp * (c2 + tp * c3));
  if (dval_dN) *dval_dN = s[1] + tp * (2.0 * c2 + 3.0 * tp * c3) / dN;
}

typedef struct {
  int    active;
  double rho_de, p_de, dp_de_dN;
} VcdmBg;

static inline VcdmBg vcdm_eval_bg(double a) {
  vcdm_ensure_init();
  VcdmBg out = {0};
  if (!g_vcdm.ready || a <= 0.0) return out;
  double N = log(a);
  int ip;
  double tp;
  if (N <= g_vcdm.N_min) {
    ip = 0;
    tp = 0.0;
    out.active = 0;
  } else {
    double x = (N - g_vcdm.N_min) / g_vcdm.dN;
    ip = (int)floor(x);
    if (ip >= g_vcdm.n_grid) {
      ip = g_vcdm.n_grid - 1;
      tp = 1.0;
    } else {
      tp = x - (double)ip;
    }
    out.active = 1;
  }
  double dN = g_vcdm.dN;
  vcdm_hermite(g_vcdm.spl[0], ip, tp, dN, &out.rho_de, NULL);
  vcdm_hermite(g_vcdm.spl[1], ip, tp, dN, &out.p_de, &out.dp_de_dN);
  return out;
}

#endif /* VCDM_TABLE_H */
