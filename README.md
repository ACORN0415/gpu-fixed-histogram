# GPU fixed histogram benchmark

A PyTorch and Triton experiment for counting integer labels on an NVIDIA GPU. `fixed_histogram` accepts a one-dimensional CUDA int64 tensor and 2 to 1,024 bins in powers of two. It ignores labels outside the range and returns an int64 tensor with the requested number of bins.

The Triton kernel counts each block separately, then PyTorch sums the partial histograms on the GPU. The output length is known before the kernel runs, so the operation can avoid reading the input extrema on the CPU. The partial results use 8 MiB for 4,194,304 labels and 1,024 bins.

## Reproduce the benchmark

Tested on Linux with Python 3.10, PyTorch 2.14.1+cu126, and Triton 3.8.0.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
bash run.sh results/local
.venv/bin/python compile_targets.py
```

## RTX 3080 results

Times are in microseconds per call. Each figure is the median of five synchronized batches that repeatedly use the same input tensor. The timing includes Python dispatch and tensor allocation.

| Labels | Bins | Distribution | `torch.bincount` | Fixed `torch.histc` | Triton |
|---:|---:|---|---:|---:|---:|
| 4,194,304 | 1,024 | Uniform | 272.6 | 73.9 | 157.4 |
| 4,194,304 | 64 | About 90% in one bin, shuffled | 1,225.0 | 951.4 | 153.3 |
| 4,194,304 | 1,024 | About 90% in one bin, shuffled | 1,481.8 | 1,231.7 | 176.5 |

All four implementations agreed on the 18 benchmark cases. The fixed-range `histc` baseline was compared on valid labels because its upper endpoint is inclusive. In the CUDA Graph probe, `histc` and Triton replayed correctly after the input changed. `bincount` failed capture at a CPU–GPU copy.

[Raw RTX 3080 timings](results/rtx3080/histogram.csv) and [offline compile results](compile-targets.csv) are included. Runtime measurements cover the RTX 3080 only. The five offline targets cover variants of Ampere, Ada, Hopper, and Blackwell.
