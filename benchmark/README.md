[中文](README.zh-CN.md)

# Benchmarks

Run the following commands from the repository root in the configured development environment.

## KVStore

Measures KVStore PUT/GET bandwidth, compression ratio, and compression/decompression throughput.

```bash
bash benchmark/kvstore/kvstore_benchmark.sh --qat
```

The launcher mirrors vLLM: the main process is the scheduler and drives one worker process per TP rank (`--ranks N`, default 1). Rank `r` uses GPU `r` and is bound to its own CPUs / QAT / DSA from `setvars.sh` (`VLLM_CPU_OMP_THREADS_BIND`, `KVSHRINK_QAT_DEVICES`, `KVSHRINK_DSA_DEVICES`), owns a `KVStore(rank=r)`, and all ranks start each timed step together. The report lists every rank plus a `Sum` row, followed by the aggregate where the wall time is the slowest rank's, like a TP forward pass.

`--qat` and/or `--iaa` select the compression engines; with neither, compression is disabled (`IAXL_KV_COMPRESSION=0`) and a warning is printed. `--dsa` enables DSA gather/scatter and `--nsys` wraps the run in Nsight Systems:

```bash
bash benchmark/kvstore/kvstore_benchmark.sh --ranks 2 --qat --iaa --dsa
bash benchmark/kvstore/kvstore_benchmark.sh --qat --shape 2 1024 16 4 128 --dtype bf16 --num-layers 32
```

By default the KV cache is filled by a real transformer prefill of `$MODEL`. The generated data is stored as `<model>_<dtype>.pt` under `--kv-data-dir` and reused whenever it matches the requested shape (rank 0 generates it, the other ranks reuse it). `--dtype` selects `bf16`, `fp8_e4m3` (per-tensor k/v scale), or `int4` (symmetric group-wise, two 4-bit values per byte), matching vLLM's quantization. Use `--data-source mock` for synthetic data:

```bash
bash benchmark/kvstore/kvstore_benchmark.sh --qat --dtype int4 \
    --prompt-file /path/to/text.txt --model-seq-len 16384
bash benchmark/kvstore/kvstore_benchmark.sh --ranks 2 --qat --data-source mock
```

`kvstore_benchmark.py` can still be run directly for a plain single-process run without CPU / accelerator binding.

## Tensor Transfer

Compares fragmented H2D and D2H transfer performance using CUDA, `cudaMemcpy3DBatchAsync`, Triton, and IAXL, and generates a result plot.

```bash
bash benchmark/tensor_xfer/tensor_xfer_benchmark.sh
```

Use `--direction h2d` or `--direction d2h` to run a single direction, and `--methods` to run only some of `cuda`, `batch`, `triton`, `iaxl`:

```bash
bash benchmark/tensor_xfer/tensor_xfer_benchmark.sh --direction h2d --methods iaxl cuda
```

`--ranks N` runs one process per TP rank (rank `r` on GPU `r`, bound like the KVStore benchmark) and reports the per-rank average.

All generated files go to `/_data/tensor_xfer_benchmark`; change it with `--output-dir`.

Add `--flamegraph` to profile with `perf record`. perf is driven through its control FIFO, so only the timed iterations are sampled (warmup is excluded), and every thread of the process is covered, including the native IAXL DSA workers. The run writes a flame graph SVG plus a `.folded` file for `flamegraph.pl` or speedscope, and keeps the raw `perf.data` for `perf report`.

```bash
bash benchmark/tensor_xfer/tensor_xfer_benchmark.sh --flamegraph tensor_xfer_flame.svg
```

This needs `perf` installed in the container and `kernel.perf_event_paranoid <= 2` on the host. Use `--flamegraph-call-graph dwarf` when binaries are built without frame pointers, and `--flamegraph-freq` to change the sampling rate. Profiling perturbs the timings, so use it for analysis runs rather than for reported numbers.
## DSA <-> GPU Memory Copy

Measures Intel DSA memmove throughput and latency between host DDR and GPU memory (H2D and D2H), scaling from 1 to N DSAs and 1 to M GPUs, with the CUDA copy engine (CE) as the baseline. GPU memory is pinned and mapped into the process with GDRCopy, so DSA reads and writes the GPU BAR directly over PCIe (peer-to-peer through IOMMU SVA). The source is a standalone C program in `benchmark/dsa/dsa_gpu/` and does not depend on the rest of the repository.

Prerequisites (host):

- Kernel booted with `intel_iommu=on,sm_on` (`tools/setup_kernel_cmdline.sh`).
- GDRCopy driver loaded, so `/dev/gdrdrv` exists (`tools/install_gdr_driver.sh`), and the GDRCopy library (`gdrapi.h`, `libgdrapi.so`), plus `libnuma` headers. Set `GDRCOPY_HOME` when GDRCopy is not installed system-wide, e.g. a build tree with `include/` and `src/libgdrapi.so`.
- One dedicated user WQ with `block_on_fault=1` on every DSA: `sudo tools/setup_dsa.sh 1`. The WQs must be idle; a dedicated WQ accepts a single client.
- Python 3 with `matplotlib` and `numpy` for the report.

Run as root from the repository root (inside or outside the container, as long as the devices are visible):

```bash
sudo bash benchmark/dsa/dsa_gpu/03_dsa_gpu_benchmark.sh            # default --full: all 1..N DSA x 1..M GPU points, about 40 minutes for 8 x 8
sudo bash benchmark/dsa/dsa_gpu/03_dsa_gpu_benchmark.sh --quick    # about 3 minutes, corner points only, no heatmaps
```

The scripts are numbered in execution order. `03_dsa_gpu_benchmark.sh` runs the other steps itself, so it is the only one needed; the others can also be run alone:

| Step | Script | Purpose |
| --- | --- | --- |
| 01 | `01_build.sh` | Build `benchmark/dsa/dsa_gpu/build/dsa_gpu_bench` |
| 02 | `02_topology.py` | Check the DSA WQs and print the DSA / GPU scaling order |
| 03 | `03_dsa_gpu_benchmark.sh` | Run 01 and 02, the tests, then 04 |
| 04 | `04_report.py --output-dir <dir>` | Render `report.html` from `results.csv` |

`--quick` covers QD=1 latency (DSA vs CE), 1 DSA to 1 GPU, all DSAs to all GPUs, and CE on 1 and all GPUs, for block sizes 1 KB to 1 MB. `--full` (the default) adds every DSA x GPU combination and CE on 1..M GPUs; it is resumable: rerunning with `--output-dir <the interrupted run's directory>` skips finished points.

By default all DSAs are used in an order that alternates NUMA nodes, and all GPUs in an order that alternates NUMA nodes and then PCIe switches, so that each step adds the least contended resource. Each DSA only serves GPUs on its own NUMA node; GPUs without a local DSA are served by all DSAs. Override the order or the parameters with `--dsas 0,8`, `--gpus 0,4`, `--sizes 4,64,1024` (KB), `--qd 32` and `--wq 0`.

The directory is self-contained and can be copied elsewhere on its own: the binary goes to `build/` and each run's results to a new `results_<date>_<time>/` inside it, so runs never mix; change the latter with `--output-dir`:

| File | Content |
| --- | --- |
| `report.html` | Self-contained report: environment and method (topology), total-throughput heatmaps #DSA x #GPU (not with `--quick`); all other numbers are in `results.csv` |
| `results.csv` | One row per (test, direction, block): total GB/s, avg/p50/p99 latency in ns, per-GPU GB/s |
| `sysinfo.txt` | CPU, kernel command line, GPU and DSA list with NUMA node and PCIe uplink, `nvidia-smi topo -m` |
| `run.log` | Commands and benchmark output, including the per-(DSA, GPU) data check |

To render the report on another machine, copy the output directory and run `python3 benchmark/dsa/dsa_gpu/04_report.py --output-dir <dir>`. The binary can also be run directly; see `benchmark/dsa/dsa_gpu/build/dsa_gpu_bench --help`.

Reference on 2x Xeon 6767P with 8x RTX 6000D (two GPUs per PCIe Gen5 x16 switch uplink): 1 DSA to 1 GPU reaches about 20.6 GB/s at 4 KB and 44.5 GB/s at 1 MB in both directions; 8 DSAs to 8 GPUs reach about 178 GB/s at 1 MB, limited by the four switch uplinks.
