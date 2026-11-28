# logq benchmark on ESP32-C3 with the Arduino IDE

Port of the ESP-IDF benchmark (`../main`) to the Arduino IDE by Paweł
Poczekajło. It runs the same code and prints the same CSV lines; only the entry
point (`log2_v3_esp32c3.ino`) and the platform functions (`bench_port.c`)
differ. Tested with Arduino-ESP32 core 3.3.12 (ESP-IDF 5.5.5, GCC 14.2.0) on a
Waveshare ESP32-C3-Zero.

## Run

1. Copy the shared sources into the sketch folder:
   `python3 make_sketch.py` (or copy by hand the files listed in it from
   `../main`, everything except `main.c`).
2. Open `log2_v3_esp32c3/log2_v3_esp32c3.ino`, select an ESP32-C3 board, set
   `BOARD_NAME` at the top of the sketch, upload, and open the serial monitor
   at 115200 baud.
3. Copy the lines starting with `CSV,` into `hw_esp32c3.csv`. The last line
   must read `checksum mismatches: 0`.

## Optimisation level

The Arduino-ESP32 core may compile sketches with `-Og -g3`. The file
`build_opt.h` in the sketch folder adds `-Os` to the command line, after the
default flags, so the benchmark is built at `-Os`, like the precompiled C
library and soft-float routines it is compared with, and like the ESP-IDF
project. The sketch prints the level it was built with (`opt: -Os`).

## Code sizes

The Arduino IDE keeps the `.elf` in its build folder (shown in the output
window with verbose compilation enabled). Then:

```sh
riscv32-esp-elf-nm -S --size-sort -t d log2_v3_esp32c3.ino.elf | grep -E ' [tTrR] (f_|q_|k_|u_|ln_|b_|l_|logq_|__log2f_data)' > sizes_esp32c3.txt
riscv32-esp-elf-readelf -p .comment log2_v3_esp32c3.ino.elf      # compiler version
```

# Sensor and control examples on ESP32-C3 (`logq_examples_esp32c3`)

Clock cycles of the four integer examples in `examples/` (NTC thermistor,
step-response PI tuning, barometric altitude, dew point) against the same
computations written with `float` and `logf`/`powf`, as usually done on a
microcontroller.

1. `python3 make_sketch.py` copies `logq.h`, `logq_tables.h`,
   `examples/logq_ln.h` and the four examples (as `ex_*.h`) into
   `logq_examples_esp32c3/`.
2. Open `logq_examples_esp32c3/logq_examples_esp32c3.ino`, set `BOARD_NAME`,
   upload, open the serial monitor at 115200 baud (built at `-Os` through
   `build_opt.h`).
3. Copy the lines starting with `CSV,` into `results/hw_esp32c3_examples.csv`.
   The last line must read `checksum mismatches: 0`: the integer results are
   then identical to those on a PC (`examples_host.c`, run by CTest as
   `example_esp32c3_checksums`; the same checksums were also obtained for
   RV32IMC in an emulator).

Columns: `mean/min/max_cycles_net` per call with interrupts disabled, minus
the cost of the timing harness (printed first); for `step_autotune` one call
is the whole identification from 600 samples. For the float versions,
`max_diff_vs_int` is the largest difference from the integer result in the
given unit (for `float_powf_isa` it is mostly the difference between the ISA
formula and the hypsometric one, about 3 m at 3000 m).

Code sizes, from the `.elf` in the Arduino build folder:

```sh
riscv32-esp-elf-nm -S --size-sort -t d logq_examples_esp32c3.ino.elf | grep -E ' [tTrR] (i_|f_|logq_|ntc_|identify|altitude_mm|dew_point_centi|logf|powf|__ieee754)' > results/sizes_esp32c3_examples.txt
```
