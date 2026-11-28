/* SPDX-License-Identifier: MIT
 * Clock cycles of the sensor and control examples of logq on a microcontroller.
 * The platform provides the four functions below (examples_port.c on the
 * ESP32-C3, ../examples_host.c on a PC). */
#ifndef EXAMPLES_CORE_H
#define EXAMPLES_CORE_H
#include <stdint.h>

uint32_t bench_cycles(void);
void bench_irq_off(void);
void bench_irq_on(void);
void bench_pause(void);

/* Runs all examples, prints CSV lines, returns the number of checksum mismatches. */
int examples_run(const char *board, unsigned mhz);

#endif
