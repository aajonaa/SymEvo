# SymEvo

**Discovering Symbolic Black-Box Optimizers through Evolutionary Program Search**

SymEvo evolves population-based optimizers represented as compact symbolic
programs. This repository releases the proposed method, the CEC2017 inputs used
during discovery, and the frozen optimizer reported in the manuscript as
\(g^\star\).

![SymEvo discovery overview](https://raw.githubusercontent.com/aajonaa/SymEvo/main/assets/symevo-discovery-overview.png)

*Overview of the SymEvo discovery process and subsequent evaluation.*

## Scope

| Path | Purpose |
|---|---|
| `symevo/` | Symbolic representation, execution, direct proxy evaluation, and island-based discovery |
| `symevo/config.py` | Source of truth for the manuscript discovery configuration |
| `discover.py` | Command-line entry point for discovery |
| `cec2017real/` | CEC2017 evaluator and dimension-30 inputs used during discovery |
| `gstar/` | Frozen \(g^\star\) implementation and serialized symbolic genome |
| `use_gstar.py` | Minimal example applying \(g^\star\) to a new objective |

## Installation

Python 3.10 or newer is required.

```bash
python -m pip install -e .
```

## Check the discovery pipeline

In this repository, *training* means evolutionary discovery of a symbolic
optimizer; no neural network is trained. A small deterministic run checks the
same representation, proxy evaluator, variation, replacement, and selection
implementation as the manuscript run:

```bash
python discover.py --quick
```

The quick run uses one island, ten initial programs, two cycles, one common
random stream, and 100 generations per proxy evaluation. It is a functionality
check, not a reproduction of the reported search. Outputs are written to
`outputs/quick/` unless `--output-dir` is supplied.
Its two-cycle, one-island budget does not activate migration, QD stagnation
recovery, or long-horizon promotion.

After installation, the equivalent command is:

```bash
symevo-discover --quick
```

## Reproduce the \(g^\star\) discovery configuration

```bash
python discover.py --reproduce-gstar
```

This command fixes the discovery seed to 32 and uses the manuscript settings:

| Component | Setting |
|---|---|
| Distributed search | 64 islands, 30 initial programs per island, 1,000 cycles |
| Parent selection | First parent from the local best six; second from the full local population |
| Variation | Crossover with probability 0.7, otherwise mutation, followed by mutation |
| Replacement | A valid unique child replaces the local worst only when its proxy loss is lower |
| Migration | Every 10 cycles, with receiver-side proxy reevaluation |
| Stagnation recovery | After 300 cycles; replace half the population; QD archive size 200; eight probes; three mutations; novelty threshold 0.15 |
| Direct proxy | CEC2017 F1, F4, F9, F12, F18, and F23 at D=30 |
| Proxy budget | Population 30, 1,000 generations, three common random streams |
| Long-horizon promotion | Every 100 cycles; top two; 10,000 generations; one stream; archive size eight; first-parent probability 0.25 |
| Final selection | Canonicalize, deduplicate, then select the minimum proxy-loss program |

The exact run is computationally expensive. Its configuration is deliberately
fixed to the reported discovery configuration.
Held-out experiments in the manuscript assess the selected optimizer; they do
not participate in repository-side selection.

Run `python discover.py --help` for the two supported modes, the seed argument,
and the output-directory override.

## CEC2017 discovery dependency

The exact dimension-30 benchmark inputs used by discovery are included under
`cec2017real/code/input_data/`, together with the C evaluator and precompiled
Windows and Linux libraries. The files originate from
[CEC2017Real](https://github.com/dmolina/cec2017real), which derives from the
[official CEC2017 benchmark](https://github.com/P-N-Suganthan/CEC2017-BoundContrained).

To rebuild the shared library from the included source:

```bash
cmake -S cec2017real/code -B cec2017real/code/build
cmake --build cec2017real/code/build --config Release
```

The loader recognizes the supplied or rebuilt library in `code/`,
`code/build/`, or `code/build/Release/`. See `cec2017real/README.md` for the
included-file scope and upstream notice. These third-party files are not
relicensed under SymEvo's MIT License.

## Use the released \(g^\star\)

Run the included example:

```bash
python use_gstar.py
```

Equivalent Python code:

```python
import numpy as np
from mealpy import FloatVar
from gstar import GStar

problem = {
    "obj_func": lambda x: float(np.sum(np.square(x))),
    "bounds": FloatVar(lb=(-5.0,) * 10, ub=(5.0,) * 10),
    "minmax": "min",
}

model = GStar(epoch=100, pop_size=30)
best = model.solve(problem, seed=32)
print(best.target.fitness)
```

`gstar/genome.json` preserves the selected symbolic program, while
`gstar/optimizer.py` provides its generated Mealpy-compatible implementation.

## Citation and license

Citation information will be added when the manuscript metadata is finalized.
SymEvo-authored code is released under the MIT License. NumPy, Mealpy,
CEC2017Real, and the official CEC2017 assets remain subject to their respective
upstream terms.
