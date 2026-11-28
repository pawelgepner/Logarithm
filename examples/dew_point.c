/* SPDX-License-Identifier: MIT
 * Example: dew point from a temperature/humidity sensor (SHT3x, BME280 class),
 * integers only, with the Magnus formula (a = 17.62, b = 243.12 C):
 *
 *   g  = ln(RH/100 %) + a T / (b + T)
 *   Td = b g / (a - g)
 *
 * One logq call (RH in 0.01 % against 10000, no division before it), one
 * division for a T/(b + T) and one for Td.  64-bit intermediates keep a T within
 * range, so no rescaling of T is needed.  The program checks T from -20 to
 * 50 C and RH from 5 to 100 % against double precision.
 */
#include <stdio.h>
#include <math.h>
#include "logq_ln.h"

#define A_Q23 147807355LL           /* 17.62 in Q23 */
#define B_C   24312                 /* 243.12 C in hundredths */

/* t_c: temperature in 0.01 C; rh: relative humidity in 0.01 % (1..10000).
 * Returns the dew point in 0.01 C. */
static int32_t dew_point_centi(int32_t t_c, uint32_t rh)
{
    int64_t g = ln_q23_ratio(rh, 10000)
              + (A_Q23 * t_c) / (B_C + t_c);                      /* Q23 */
    int64_t num = (int64_t)B_C * g, den = A_Q23 - g;
    return (int32_t)((num + (num < 0 ? -den / 2 : den / 2)) / den);
}

#ifndef LOGQ_EXAMPLE_NO_MAIN
static double dew_point_double(double t, double rh)
{
    double g = log(rh / 100.0) + 17.62 * t / (243.12 + t);
    return 243.12 * g / (17.62 - g);
}

int main(void)
{
    double worst = 0;
    int t, rh;
    for (t = -2000; t <= 5000; t += 50)
        for (rh = 500; rh <= 10000; rh += 100) {
            double d = fabs(dew_point_centi(t, (uint32_t)rh) / 100.0
                            - dew_point_double(t / 100.0, rh / 100.0));
            if (d > worst) worst = d;
        }
    printf("25.00 C, 50 %%: dew point %.2f C (double: %.4f C)\n",
           dew_point_centi(2500, 5000) / 100.0, dew_point_double(25, 50));
    printf("-20..50 C, 5..100 %%: largest difference from double precision %.4f C\n", worst);
    return worst > 0.01;
}
#endif
