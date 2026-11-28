/* SPDX-License-Identifier: MIT
 * Example: identification of a first-order-plus-dead-time process from a step
 * response and PI tuning, on the microcontroller, integers only.
 *
 *   y(t) = y_inf (1 - exp(-(t - L)/tau))   =>   ln((y_inf - y)/y_inf) = -t/tau + L/tau
 *
 * Each sample with 0.1 < y/y_inf < 0.95 costs one logq call (a ratio of two ADC
 * values, no division).  A least-squares line through the points gives tau and
 * the dead time L; the IMC/SIMC rule then gives Kp = tau / (K (lambda + L)),
 * Ti = tau.  The program simulates a heater-like process with ADC noise and
 * compares the integer identification with the same computation in double
 * precision and with the true parameters.
 */
#include <stdio.h>
#include <math.h>
#include "logq_ln.h"

#define TS_MS   500                 /* sampling period */
#define NS      600                 /* 300 s of response */
#define DU      1000                /* input step, in actuator units (per mille) */

struct fopdt { int32_t tau_ms, l_ms, k_milli, kp_micro; };

static struct fopdt identify(const uint16_t *y, int n, int32_t lambda_ms)
{
    struct fopdt r;
    int64_t sk = 0, sz = 0, skz = 0, skk = 0, num, den, a, b;
    uint32_t yinf = 0;
    int i, m = 0;
    for (i = n - 40; i < n; i++) yinf += y[i];
    yinf = (yinf + 20) / 40;                                   /* final value */
    for (i = 0; i < n; i++) {
        if (10u * y[i] <= yinf || 20u * y[i] >= 19u * yinf) continue;
        {
            int32_t z = ln_q23_ratio(yinf - y[i], yinf);        /* Q8.23, < 0 */
            sk += i; sz += z; skz += (int64_t)i * z; skk += (int64_t)i * i; m++;
        }
    }
    num = m * skz - sk * sz;
    den = m * skk - sk * sk;
    a = (num + (num < 0 ? -den / 2 : den / 2)) / den;          /* Q23 per sample */
    b = (sz - a * sk) / m;                                     /* Q23 = L/tau */
    r.tau_ms = (int32_t)(-((int64_t)TS_MS << 23) / a);
    r.l_ms = (int32_t)((b * r.tau_ms) >> 23);
    r.k_milli = (int32_t)(1000LL * yinf / DU);
    r.kp_micro = (int32_t)(1000000000LL * r.tau_ms / ((int64_t)r.k_milli * (lambda_ms + r.l_ms)));
    return r;
}

#ifndef LOGQ_EXAMPLE_NO_MAIN
static const double TAU_TRUE = 40.0, L_TRUE = 5.0, GAIN_TRUE = 3.0;  /* counts/unit */

static void identify_double(const uint16_t *y, int n, double *tau, double *l)
{
    double yinf = 0, sk = 0, sz = 0, skz = 0, skk = 0, a, b;
    int i, m = 0;
    for (i = n - 40; i < n; i++) yinf += y[i];
    yinf = floor(yinf / 40 + 0.5);
    for (i = 0; i < n; i++) {
        if (10.0 * y[i] <= yinf || 20.0 * y[i] >= 19.0 * yinf) continue;
        {
            double z = log((yinf - y[i]) / yinf);
            sk += i; sz += z; skz += i * z; skk += (double)i * i; m++;
        }
    }
    a = (m * skz - sk * sz) / (m * skk - sk * sk);
    b = (sz - a * sk) / m;
    *tau = -TS_MS / 1000.0 / a;
    *l = b * *tau;
}

int main(void)
{
    static uint16_t y[NS];
    uint32_t seed = 12345;
    double tau_d, l_d;
    struct fopdt r;
    int i;
    for (i = 0; i < NS; i++) {
        double t = i * TS_MS / 1000.0;
        double v = t > L_TRUE ? GAIN_TRUE * DU * (1 - exp(-(t - L_TRUE) / TAU_TRUE)) : 0;
        seed = seed * 1664525u + 1013904223u;
        y[i] = (uint16_t)lrint(v + 100 + (int)(seed >> 29) - 3.5);   /* noise -3..+4 counts */
        y[i] = (uint16_t)(y[i] >= 100 ? y[i] - 100 : 0);
    }
    r = identify(y, NS, 20000);                                  /* lambda = 20 s */
    identify_double(y, NS, &tau_d, &l_d);
    printf("integer : tau = %.3f s, L = %.3f s, K = %.3f, Kp = %.4f, Ti = %.3f s\n",
           r.tau_ms / 1000.0, r.l_ms / 1000.0, r.k_milli / 1000.0, r.kp_micro / 1e6,
           r.tau_ms / 1000.0);
    printf("double  : tau = %.3f s, L = %.3f s\n", tau_d, l_d);
    printf("true    : tau = %.3f s, L = %.3f s, K = %.3f\n", TAU_TRUE, L_TRUE, GAIN_TRUE);
    return fabs(r.tau_ms / 1000.0 - tau_d) > 0.005 || fabs(r.l_ms / 1000.0 - l_d) > 0.005;
}
#endif
