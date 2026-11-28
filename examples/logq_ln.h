/* SPDX-License-Identifier: MIT
 * Natural logarithms in Q8.23 built on logq, shared by the sensor examples.
 *
 *   ln(v)   = log2(v) * ln 2                 for an integer v >= 1
 *   ln(a/b) = (log2(a) - log2(b)) * ln 2     for integers a, b >= 1
 *
 * The ratio form needs no division: sensor ratios such as R/R0, (y_inf - y)/y_inf
 * or RH/100 % are passed as two integers.  A Q8.23 argument x is the integer
 * pair (x, 2^23).  Only integer operations are executed.
 *
 * Each example program defines its computing functions first and its
 * double-precision check and main() under #ifndef LOGQ_EXAMPLE_NO_MAIN, so the
 * functions can be reused, e.g. by the ESP32-C3 benchmark of the examples.
 */
#ifndef LOGQ_LN_H
#define LOGQ_LN_H
#include <stdint.h>
#include "logq.h"

#define LN2_Q30 744261118                    /* ln 2 = 0.693147... in Q30 */

static inline int32_t ln_q23_from_log2(int64_t d)          /* d: log2 in Q23 */
{
    return (int32_t)((d * LN2_Q30 + (1 << 29)) >> 30);
}

/* Default: quadratic variant A2_16u (log2 error 3.4e-6, 192 B of tables). */
static inline int32_t ln_q23_ratio(uint32_t a, uint32_t b)   /* a, b >= 1 */
{
    return ln_q23_from_log2((int64_t)logq_A2_16u_q23_u32(a) - logq_A2_16u_q23_u32(b));
}

/* Cubic variant A3_16u (log2 error 1e-7, 256 B of tables). */
static inline int32_t ln_q23_ratio_a3(uint32_t a, uint32_t b)
{
    return ln_q23_from_log2((int64_t)logq_A3_16u_q23_u32(a) - logq_A3_16u_q23_u32(b));
}

static inline int32_t ln_q23_u32(uint32_t v)                 /* v >= 1 */
{
    return ln_q23_ratio(v, 1);
}

#endif
