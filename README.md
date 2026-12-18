# Kaggle Santa 2026 H100 solver

Companion code for the Nebius cookbook **Breaking the 50-Bit Multiplication Trap: Kaggle Santa 2026 on Preemptible Nebius H100s** ([nebius/dev.nebius.com#71](https://github.com/nebius/dev.nebius.com/pull/71)).

This is the GOLD-V10 production sweep: a 16-context H100 CUDA meet-in-the-middle engine, top-cloud curriculum, multi-basin annealing, and exact 48-register packing.

| File | Role |
| --- | --- |
| `gold_bilevel_h100.cu` | H100 DAG solver (the cookbook's `h100_dag_solver.cu`) |
| `gpu_bilevel_rebuilder.cuh` | 16-context HBM3 hash / Bloom / radix tables and 5-op / 6-op closures |
| `gpjw_engine_v15.hpp` | Value-set annealing engine used by stage 2 |
| `pack48_gold.cpp` | Exact 48-register packer (the cookbook's `pack48.cpp`) |
| `run_v10_sweep.py` | Per-puzzle sweep, `verify_prog`, and checkpoint upload (the cookbook's `run_sweep.py`) |
| `launch_nebius_v10_sweep.py` | Headless preemptible `gpu-h100-sxm` launcher |

`launch_nebius_v10_sweep.py` reads `NEBIUS_PROJECT_ID`, `NEBIUS_SUBNET_ID`, `KAGGLE_USERNAME`, and `KAGGLE_KEY` from the environment. Puzzle inputs and incumbent programs are downloaded at boot; they are not in this repository.

Build on an H100:

```bash
nvcc -O3 -std=c++17 -arch=native -Xcompiler -pthread gold_bilevel_h100.cu -o gold_bilevel_h100
g++ -O3 -std=c++17 -pthread pack48_gold.cpp -o pack48_gold
```
