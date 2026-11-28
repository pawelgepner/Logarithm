/* SPDX-License-Identifier: MIT
 * Example: altitude above a reference point from a barometric pressure sensor,
 * integers only.
 *
 * The ISA formula h = 44330 (1 - (p/p0)^0.1903) needs a power with a
 * non-integer exponent, i.e. a logarithm and an exponential.  The hypsometric
 * equation needs the logarithm only:
 *
 *   h = (R_d / g) * Tm * ln(p0/p),     R_d / g = 29.2712 m/K,
 *
 * with Tm the mean temperature of the air column.  Taking Tm = T0 (the
 * temperature at the reference point) is the usual scale-height approximation,
 * 11 m too high at 1000 m.  One correction with the standard lapse rate,
 * Tm = T0 - 0.00325 K/m * h, costs two multiplications and brings the error
 * below 0.3 m at 1000 m.  Pressures are Q24.8 pascals as delivered by
 * BMP280-class sensors.  The program compares the result with the same
 * formula in double precision and with the ISA formula.
 */
#include <stdio.h>
#include <math.h>
/* Centimetres matter here, so this example uses the cubic variant A3_16u
 * (ln_q23_ratio_a3)
 * with log2 error 1e-7, i.e. 1 mm at 1000 m, instead of the default A2_16u
 * (3.4e-6, about 2 cm). */
#include "logq_ln.h"

#define RG_Q16  1918314             /* R_d/g = 29.27121 m/K, as mm per mK, in Q16 */

/* Altitude in millimetres; p and p0 in Q24.8 Pa, t0 in mK. */
static int32_t altitude_mm(uint32_t p_q8, uint32_t p0_q8, int32_t t0_mk, int corrected)
{
    int32_t l = ln_q23_ratio_a3(p0_q8, p_q8);                        /* ln(p0/p), Q8.23 */
    int64_t h = (((RG_Q16 * (int64_t)t0_mk) >> 16) * l) >> 23;
    if (corrected) {
        int64_t tm = t0_mk - h * 13 / 4000;                       /* 0.00325 mK/mm */
        h = (((RG_Q16 * tm) >> 16) * l) >> 23;
    }
    return (int32_t)h;
}

#ifndef LOGQ_EXAMPLE_NO_MAIN
static double altitude_double(double p, double p0, double t0, int corrected)
{
    double l = log(p0 / p), h = 29.27121 * t0 * l;
    if (corrected) h = 29.27121 * (t0 - 0.00325 * h) * l;
    return h;
}

int main(void)
{
    const double p0 = 101325.0, t0 = 288.15;
    double worst = 0;
    int h_true;
    for (h_true = 0; h_true <= 3000; h_true += 10) {
        double p = p0 * pow(1 - h_true / 44330.0, 1 / 0.1903);
        uint32_t pq = (uint32_t)lrint(p * 256), p0q = (uint32_t)lrint(p0 * 256);
        double h1 = altitude_mm(pq, p0q, 288150, 0) / 1000.0;
        double h2 = altitude_mm(pq, p0q, 288150, 1) / 1000.0;
        double d = fabs(h2 - altitude_double(pq / 256.0, p0, t0, 1));
        if (d > worst) worst = d;
        if (h_true % 500 == 0)
            printf("ISA %4d m: scale height %8.2f m, corrected %8.3f m\n", h_true, h1, h2);
    }
    printf("0..3000 m: largest difference from double precision %.4f m\n", worst);
    return worst > 0.01;
}
#endif
