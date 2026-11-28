/* SPDX-License-Identifier: MIT
 * Natural logarithms in Q8.23 built on logq, shared by the sensor examples.
 *
 *   ln(v)   = log2(v) * ln 2                 for an integer v >= 1
 *   ln(a/b) = (log2(a) - log2(b)) * ln 2     for integers a, b >= 1
 *
 * The ratio form needs no division: sensor ratios such as R/R0, (y_inf - y)/y_inf
 * or RH/100 % are passed as two integers.  A Q8.23 argument x is the integer
 * pair (x, 2^23).  Only integer operations are executed.
 */
#ifndef LOGQ_LN_H
#define LOGQ_LN_H
#include <stdint.h>
#include "logq.h"

#ifndef LOGQ_LN_LOG2
#define LOGQ_LN_LOG2 logq_A2_16u_q23_u32     /* any family-A integer entry point */
#endif

#define LN2_Q30 744261118                    /* ln 2 = 0.693147... in Q30 */

static inline int32_t ln_q23_ratio(uint32_t a, uint32_t b)   /* a, b >= 1 */
{
    int64_t d = (int64_t)LOGQ_LN_LOG2(a) - LOGQ_LN_LOG2(b);
    return (int32_t)((d * LN2_Q30 + (1 << 29)) >> 30);
}

static inline int32_t ln_q23_u32(uint32_t v)                 /* v >= 1 */
{
    return ln_q23_ratio(v, 1);
}

#endif
