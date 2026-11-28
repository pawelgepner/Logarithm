/* SPDX-License-Identifier: MIT
 * Example: temperature from an NTC thermistor read by a 12-bit ADC, integers only.
 *
 * Divider: supply -- R_FIX -- ADC -- NTC -- ground, ADC referenced to the supply,
 * so R_ntc = R_FIX * adc / (4096 - adc).  The beta model
 *
 *   R = R0 exp(beta (1/T - 1/T0))   =>   T = beta T0 / (beta + T0 ln(R/R0))
 *
 * needs one natural logarithm, obtained from logq as a ratio of two integers,
 * ln(R_FIX adc / (R0 (4096 - adc))); no division precedes it and no
 * floating-point operation is executed.  The Steinhart-Hart equation
 * 1/T = A + B ln R + C (ln R)^3 uses the same logarithm.
 * The program checks every ADC code from 40 to 4056 against double precision.
 */
#include <stdio.h>
#include <math.h>
#include "logq_ln.h"

#define ADC_FS  4096        /* 12-bit converter */
#define R_FIX   10000       /* ohm */
#define R0      10000       /* ohm at T0 */
#define BETA    3950        /* K */
#define T0_MK   298150      /* T0 = 25 C in millikelvin */

/* Temperature in hundredths of a degree Celsius. */
static int32_t ntc_centi_celsius(uint32_t adc)
{
    int32_t lnr = ln_q23_ratio((uint32_t)R_FIX * adc, (uint32_t)R0 * (ADC_FS - adc));
    int64_t den = ((int64_t)BETA << 23) + (int64_t)T0_MK * lnr / 1000;   /* Q23 */
    int64_t t_mk = (((int64_t)BETA * T0_MK << 23) + den / 2) / den;
    return (int32_t)((t_mk - 273150 + (t_mk >= 273150 ? 5 : -5)) / 10);
}

#ifndef LOGQ_EXAMPLE_NO_MAIN
static double ntc_reference(unsigned adc)
{
    double r = (double)R_FIX * adc / (R0 * (double)(ADC_FS - adc));
    return 1.0 / (1.0 / (T0_MK / 1000.0) + log(r) / BETA) - 273.15;
}

int main(void)
{
    double worst = 0, lsb = fabs(ntc_reference(2049) - ntc_reference(2048));
    unsigned adc;
    for (adc = 40; adc <= ADC_FS - 40; adc++) {
        double ref = ntc_reference(adc), got = ntc_centi_celsius(adc) / 100.0;
        double d = fabs(got - ref);
        if (d > worst) worst = d;
        if (adc % 1000 == 0) printf("adc %4u: %8.2f C (double: %8.4f C)\n", adc, got, ref);
    }
    printf("ADC 40..4056: largest difference from double precision %.4f C "
           "(output resolution 0.01 C; one ADC step at 25 C is %.3f C)\n", worst, lsb);
    return worst > 0.01;
}
#endif
