/* SPDX-License-Identifier: MIT
 * PC build of the ESP32-C3 examples benchmark (logq_examples_esp32c3/examples_core.c):
 * checks that the integer results match the EXPECTED_* checksums used on the
 * board.  "Cycles" are nanoseconds here and only show that the code runs.
 * Built and run by CTest (example_esp32c3_checksums). */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <time.h>
#include "examples_core.h"

uint32_t bench_cycles(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)(ts.tv_sec * 1000000000ull + ts.tv_nsec);
}
void bench_irq_off(void) {}
void bench_irq_on(void) {}
void bench_pause(void) {}

int main(void)
{
    return examples_run("host", 0) != 0;
}
