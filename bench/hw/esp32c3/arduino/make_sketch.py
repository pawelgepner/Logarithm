#!/usr/bin/env python3
"""Copy the shared sources into the two Arduino sketch folders.

log2_v3_esp32c3: benchmark sources from ../main.
logq_examples_esp32c3: include/logq.h, include/logq_tables.h,
examples/logq_ln.h and the four sensor examples (as ex_*.h).

The Arduino IDE compiles only the files inside the sketch folder, so the
shared sources (bench_core.c and the headers) are copied there.  main.c is
not copied: the sketch provides setup() and bench_port.c instead.
Run again after any change in ../main.
"""
import shutil
from pathlib import Path

here = Path(__file__).resolve().parent
src = here.parent / "main"
dst = here / "log2_v3_esp32c3"
files = ["bench_core.c", "bench_core.h", "logq.h", "logq_tables.h",
         "aor_log2f.c", "fbsd_log2f.c", "cmsis_log_q31.c",
         "legacy_algos.h", "inputs.h", "expected.h"]
for name in files:
    shutil.copy2(src / name, dst / name)
    print("copied", name)
print("Open", dst / "log2_v3_esp32c3.ino", "in the Arduino IDE.")

# Sketch with the sensor and control examples (examples/*.c of the repository).
repo = here.parents[3]
dst2 = here / "logq_examples_esp32c3"
for name in ["logq.h", "logq_tables.h"]:
    shutil.copy2(repo / "include" / name, dst2 / name)
    print("copied", name)
shutil.copy2(repo / "examples" / "logq_ln.h", dst2 / "logq_ln.h")
print("copied logq_ln.h")
for ex in ["ntc_thermistor", "step_autotune", "baro_altitude", "dew_point"]:
    shutil.copy2(repo / "examples" / (ex + ".c"), dst2 / ("ex_" + ex + ".h"))
    print("copied", ex + ".c", "as", "ex_" + ex + ".h")
print("Open", dst2 / "logq_examples_esp32c3.ino", "in the Arduino IDE.")
