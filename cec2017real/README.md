# Vendored CEC2017 discovery runtime

This directory contains the exact CEC2017Real evaluator and input subset used
during SymEvo discovery.

## Included files

- `code/cec17_test_func.c`: upstream CEC2017 single-objective evaluator;
- `code/cec17_test_func.dll`: Windows shared library used by the discovery code;
- `code/libcec17_test_func.so`: corresponding Linux shared library;
- `code/input_data/`: all rotation, shift, and shuffle inputs for
  dimension 30 and functions F1--F30;
- `code/CMakeLists.txt`: minimal build definition for the included evaluator.

SymEvo discovery is fixed to dimension 30, so inputs for other dimensions are
not required to reproduce the reported process. Obtain them from upstream for
independent uses at other dimensions.

## Origin and terms

The precompiled libraries read `code/input_data/`; binary inspection and a
runtime check confirmed that this is the dataset used by the discovery code.
The included C source uses the same path and retains the benchmark's F2
exclusion used by SymEvo.

The evaluator and inputs were obtained from:

- CEC2017Real: https://github.com/dmolina/cec2017real
- Official CEC2017 distribution:
  https://github.com/P-N-Suganthan/CEC2017-BoundContrained

These are third-party benchmark files. The SymEvo MIT License does not apply
to them. They are included to identify and preserve the benchmark implementation
used for scientific reproduction; users remain responsible for complying with
the upstream terms.

## Build

Precompiled Windows and Linux libraries are included. To rebuild:

```bash
cmake -S cec2017real/code -B cec2017real/code/build
cmake --build cec2017real/code/build --config Release
```
