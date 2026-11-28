/* SPDX-License-Identifier: MIT
 * Clock cycles of the four sensor and control examples of logq
 * (examples/ntc_thermistor.c, step_autotune.c, baro_altitude.c, dew_point.c)
 * against the same computations written with float and logf/powf, as they are
 * usually written for a microcontroller.
 *
 * The integer functions are taken unchanged from examples/ (copied here as
 * ex_*.h by ../make_sketch.py).  All inputs are generated with integer
 * arithmetic, so a PC and the board see identical data: the checksums of the
 * integer results must equal the EXPECTED_* values below, computed on a PC
 * (../examples_host.c, also run by CTest).  The float versions are checked
 * against the integer ones (largest difference, in the output unit).
 *
 * Every call is timed alone with interrupts disabled; the mean cost of the
 * timing harness with an empty function is subtracted ("net" cycles).
 */
#define LOGQ_EXAMPLE_NO_MAIN
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "examples_core.h"
#include "ex_ntc_thermistor.h"
#include "ex_step_autotune.h"
#include "ex_baro_altitude.h"
#include "ex_dew_point.h"

#define NOINL __attribute__((noinline))

/* Checksums of the integer results, computed on a PC. */
#define EXPECTED_NTC   0xd7ecd6d2u
#define EXPECTED_TUNE  0x292c2b24u
#define EXPECTED_BARO  0xcc2b8160u
#define EXPECTED_DEW   0x57be7b4cu

#define P0_Q8   (101325u * 256u)    /* reference pressure, Q24.8 Pa */
#define BARO_T0_MK 288150           /* reference temperature, mK */
#define LAMBDA_MS 20000             /* closed-loop time constant for PI tuning */

/* ---- integer versions (logq) ---- */
NOINL static int32_t i_empty(uint32_t x)          { return (int32_t)x; }
NOINL static int32_t i_ntc(uint32_t adc)          { return ntc_centi_celsius(adc); }
NOINL static int32_t i_baro(uint32_t p_q8)        { return altitude_mm(p_q8, P0_Q8, BARO_T0_MK, 1); }
NOINL static int32_t i_dew(int32_t t_c, uint32_t rh) { return dew_point_centi(t_c, rh); }
NOINL static struct fopdt i_tune(const uint16_t *y) { return identify(y, NS, LAMBDA_MS); }

/* ---- the same computations with float and the C library ---- */
NOINL static int32_t f_ntc(uint32_t adc)
{
    float r = (float)R_FIX * (float)adc / ((float)R0 * (float)(ADC_FS - adc));
    float t = 1.0f / (1.0f / ((float)T0_MK / 1000.0f) + logf(r) / (float)BETA) - 273.15f;
    return (int32_t)lrintf(t * 100.0f);
}

NOINL static int32_t f_baro_pow(uint32_t p_q8)          /* ISA formula, as in sensor drivers */
{
    float p = (float)p_q8 / 256.0f;
    return (int32_t)lrintf(44330.0f * (1.0f - powf(p / 101325.0f, 0.1903f)) * 1000.0f);
}

NOINL static int32_t f_baro_log(uint32_t p_q8)          /* same formula as the integer version */
{
    float l = logf(101325.0f / ((float)p_q8 / 256.0f));
    float h = 29.27121f * 288.15f * l;
    h = 29.27121f * (288.15f - 0.00325f * h) * l;
    return (int32_t)lrintf(h * 1000.0f);
}

NOINL static int32_t f_dew(int32_t t_c, uint32_t rh)
{
    float t = (float)t_c / 100.0f;
    float g = logf((float)rh / 10000.0f) + 17.62f * t / (243.12f + t);
    return (int32_t)lrintf(243.12f * g / (17.62f - g) * 100.0f);
}

NOINL static struct fopdt f_tune(const uint16_t *y)
{
    struct fopdt r;
    float yinf = 0, sk = 0, sz = 0, skz = 0, skk = 0, a, b, tau, l, k;
    int i, m = 0;
    for (i = NS - 40; i < NS; i++) yinf += y[i];
    yinf = floorf(yinf / 40.0f + 0.5f);
    for (i = 0; i < NS; i++) {
        float z;
        if (10.0f * y[i] <= yinf || 20.0f * y[i] >= 19.0f * yinf) continue;
        z = logf((yinf - y[i]) / yinf);
        sk += i; sz += z; skz += i * z; skk += (float)i * i; m++;
    }
    a = (m * skz - sk * sz) / (m * skk - sk * sk);
    b = (sz - a * sk) / m;
    tau = -(TS_MS / 1000.0f) / a;
    l = b * tau;
    k = yinf / DU;
    r.tau_ms = (int32_t)lrintf(tau * 1000.0f);
    r.l_ms = (int32_t)lrintf(l * 1000.0f);
    r.k_milli = (int32_t)lrintf(k * 1000.0f);
    r.kp_micro = (int32_t)lrintf(1e6f * tau / (k * (LAMBDA_MS / 1000.0f + l)));
    return r;
}

/* ---- inputs, generated with integers only ---- */
static uint16_t y_step[NS];

/* First-order lag with dead time sampled every 0.5 s: gain 3 counts per unit,
 * tau = 40 s, dead time 5 s, step of DU units, ADC noise -3..+4 counts. */
static void make_step_response(void)
{
    const int64_t a_q24 = 208411;                  /* 1 - exp(-0.5/40) in Q24 */
    const int64_t target = (int64_t)3 * DU << 16;  /* Q16 counts */
    int64_t x = 0;
    uint32_t seed = 12345;
    int i;
    for (i = 0; i < NS; i++) {
        int32_t v;
        if (i > 10) x += ((target - x) * a_q24) >> 24;
        seed = seed * 1664525u + 1013904223u;
        v = (int32_t)(x >> 16) + (int32_t)(seed >> 29) - 3;
        y_step[i] = (uint16_t)(v < 0 ? 0 : v);
    }
}

/* ---- timing and checking ---- */
struct stat { uint64_t sum; uint32_t min, max, n; };

static void st_add(struct stat *s, uint32_t c)
{
    if (s->n == 0 || c < s->min) s->min = c;
    if (s->n == 0 || c > s->max) s->max = c;
    s->sum += c; s->n++;
}

static uint32_t fnv(uint32_t h, int32_t v)
{
    int i;
    for (i = 0; i < 4; i++) { h ^= (uint32_t)v >> (8 * i) & 0xFFu; h *= 16777619u; }
    return h;
}

#define TIMED(dst, call)                                    \
    do { uint32_t c0_, c1_;                                 \
         bench_irq_off(); c0_ = bench_cycles();             \
         dst = call;                                        \
         c1_ = bench_cycles(); bench_irq_on();              \
         st_add(&st, c1_ - c0_); } while (0)

static const char *g_board;
static unsigned g_mhz;
static uint32_t g_overhead;
static int g_mismatch;

static void row(const char *ex, const char *impl, const struct stat *st,
                int is_int, uint32_t sum, uint32_t expected, double maxdiff, const char *unit)
{
    uint32_t mean = (uint32_t)((st->sum + st->n / 2) / st->n);
    uint32_t ov = g_overhead;
    printf("CSV,%s,%u,%s,%s,%u,%lu,%lu,%lu,", g_board, g_mhz, ex, impl, (unsigned)st->n,
           (unsigned long)(mean > ov ? mean - ov : 0), (unsigned long)(st->min > ov ? st->min - ov : 0),
           (unsigned long)(st->max > ov ? st->max - ov : 0));
    if (is_int) {
        int ok = (sum == expected);
        if (!ok) g_mismatch++;
        printf("0x%08lx,0x%08lx,%d,,%s\n", (unsigned long)sum, (unsigned long)expected, ok, unit);
    } else {
        printf(",,,%.4g,%s\n", maxdiff, unit);
    }
}

int examples_run(const char *board, unsigned mhz)
{
    struct stat st;
    uint32_t sum, a, p;
    int32_t t, r, ri, rf;
    double md;
    int k;
    volatile int32_t sink;

    g_board = board; g_mhz = mhz; g_mismatch = 0;
    make_step_response();
    printf("CSV,board,mhz,example,impl,calls,mean_cycles_net,min_cycles_net,max_cycles_net,"
           "checksum,expected,match,max_diff_vs_int,unit\n");

    /* harness cost */
    st.sum = 0; st.n = 0;
    for (a = 0; a < 1000; a++) { TIMED(r, i_empty(a)); sink = r; }
    g_overhead = (uint32_t)((st.sum + st.n / 2) / st.n);
    printf("timing overhead (subtracted): %lu cycles\n", (unsigned long)g_overhead);
    bench_pause();

    /* NTC thermistor: every ADC code 40..4056 */
    st.sum = 0; st.n = 0; sum = 2166136261u;
    for (a = 40; a <= ADC_FS - 40; a++) { TIMED(r, i_ntc(a)); sum = fnv(sum, r); }
    row("ntc_thermistor", "logq_int", &st, 1, sum, EXPECTED_NTC, 0, "0.01C");
    bench_pause();
    st.sum = 0; st.n = 0; md = 0;
    for (a = 40; a <= ADC_FS - 40; a++) {
        TIMED(rf, f_ntc(a)); ri = i_ntc(a);
        if (fabs((double)rf - ri) > md) md = fabs((double)rf - ri);
    }
    row("ntc_thermistor", "float_logf", &st, 0, 0, 0, md / 100.0, "C");
    bench_pause();

    /* step response identification and PI tuning: whole computation, 600 samples */
    {
        struct fopdt q = { 0, 0, 0, 0 }, qf = { 0, 0, 0, 0 };
        st.sum = 0; st.n = 0;
        for (k = 0; k < 10; k++) { TIMED(q, i_tune(y_step)); }
        sum = fnv(fnv(fnv(fnv(2166136261u, q.tau_ms), q.l_ms), q.k_milli), q.kp_micro);
        printf("step_autotune logq_int: tau %ld ms, L %ld ms, K %ld/1000, Kp %ld/1e6\n",
               (long)q.tau_ms, (long)q.l_ms, (long)q.k_milli, (long)q.kp_micro);
        row("step_autotune", "logq_int", &st, 1, sum, EXPECTED_TUNE, 0, "ms");
        bench_pause();
        st.sum = 0; st.n = 0;
        for (k = 0; k < 10; k++) { TIMED(qf, f_tune(y_step)); }
        printf("step_autotune float_logf: tau %ld ms, L %ld ms, K %ld/1000, Kp %ld/1e6\n",
               (long)qf.tau_ms, (long)qf.l_ms, (long)qf.k_milli, (long)qf.kp_micro);
        md = fabs((double)qf.tau_ms - q.tau_ms);
        if (fabs((double)qf.l_ms - q.l_ms) > md) md = fabs((double)qf.l_ms - q.l_ms);
        row("step_autotune", "float_logf", &st, 0, 0, 0, md, "ms");
        bench_pause();
    }

    /* barometric altitude: 101300 Pa down to 70000 Pa, step 100 Pa */
    st.sum = 0; st.n = 0; sum = 2166136261u;
    for (p = 101300; p >= 70000; p -= 100) { TIMED(r, i_baro(p * 256u)); sum = fnv(sum, r); }
    row("baro_altitude", "logq_int", &st, 1, sum, EXPECTED_BARO, 0, "mm");
    bench_pause();
    st.sum = 0; st.n = 0; md = 0;
    for (p = 101300; p >= 70000; p -= 100) {
        TIMED(rf, f_baro_log(p * 256u)); ri = i_baro(p * 256u);
        if (fabs((double)rf - ri) > md) md = fabs((double)rf - ri);
    }
    row("baro_altitude", "float_logf", &st, 0, 0, 0, md / 1000.0, "m");
    bench_pause();
    st.sum = 0; st.n = 0; md = 0;
    for (p = 101300; p >= 70000; p -= 100) {
        TIMED(rf, f_baro_pow(p * 256u)); ri = i_baro(p * 256u);
        if (fabs((double)rf - ri) > md) md = fabs((double)rf - ri);
    }
    row("baro_altitude", "float_powf_isa", &st, 0, 0, 0, md / 1000.0, "m");
    bench_pause();

    /* dew point: -20..50 C step 1 C, RH 5..100 % step 5 % */
    st.sum = 0; st.n = 0; sum = 2166136261u;
    for (t = -2000; t <= 5000; t += 100)
        for (a = 500; a <= 10000; a += 500) { TIMED(r, i_dew(t, a)); sum = fnv(sum, r); }
    row("dew_point", "logq_int", &st, 1, sum, EXPECTED_DEW, 0, "0.01C");
    bench_pause();
    st.sum = 0; st.n = 0; md = 0;
    for (t = -2000; t <= 5000; t += 100)
        for (a = 500; a <= 10000; a += 500) {
            TIMED(rf, f_dew(t, a)); ri = i_dew(t, a);
            if (fabs((double)rf - ri) > md) md = fabs((double)rf - ri);
        }
    row("dew_point", "float_logf", &st, 0, 0, 0, md / 100.0, "C");

    (void)sink;
    printf("checksum mismatches: %d\n", g_mismatch);
    return g_mismatch;
}
