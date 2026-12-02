[English](README.md)

# 性能测试

请在配置好的开发环境中，从仓库根目录运行以下命令。

## KVStore

测试 KVStore 的 PUT/GET 带宽、压缩率以及压缩/解压吞吐量。

```bash
bash benchmark/kvstore/kvstore_benchmark.sh --qat
```

启动脚本模仿 vLLM 的结构：主进程作为 scheduler，为每个 TP rank 启动一个 worker 进程（`--ranks N`，默认 1）。rank `r` 使用 GPU `r`，按 `setvars.sh` 中的 per-rank 配置绑定自己的 CPU / QAT / DSA（`VLLM_CPU_OMP_THREADS_BIND`、`KVSHRINK_QAT_DEVICES`、`KVSHRINK_DSA_DEVICES`），拥有独立的 `KVStore(rank=r)`，所有 rank 同时开始每个计时步骤。报告先列出每个 rank 及 `Sum` 行，再给出汇总结果，其中耗时取最慢的 rank，与 TP 前向一致。

`--qat` 和/或 `--iaa` 选择压缩引擎；两者都不指定时关闭压缩（`IAXL_KV_COMPRESSION=0`）并打印警告。`--dsa` 启用 DSA gather/scatter，`--nsys` 用 Nsight Systems 包裹运行：

```bash
bash benchmark/kvstore/kvstore_benchmark.sh --ranks 2 --qat --iaa --dsa
bash benchmark/kvstore/kvstore_benchmark.sh --qat --shape 2 1024 16 4 128 --dtype bf16 --num-layers 32
```

默认使用 `$MODEL` 真实模型预填充生成 KV cache 数据，结果以 `<model>_<dtype>.pt` 保存在 `--kv-data-dir` 中，shape 匹配时直接复用（由 rank 0 生成，其余 rank 复用）。`--dtype` 支持 `bf16`、`fp8_e4m3`（per-tensor k/v scale）和 `int4`（对称 group-wise，每字节两个 4bit 值），量化方式与 vLLM 保持一致。使用 `--data-source mock` 可改用合成数据：

```bash
bash benchmark/kvstore/kvstore_benchmark.sh --qat --dtype int4 \
    --prompt-file /path/to/text.txt --model-seq-len 16384
bash benchmark/kvstore/kvstore_benchmark.sh --ranks 2 --qat --data-source mock
```

也可以直接运行 `kvstore_benchmark.py`，即不做 CPU / 加速器绑定的单进程测试。

## Tensor Transfer

对比 CUDA、`cudaMemcpy3DBatchAsync`、Triton 和 IAXL 的碎片化 H2D/D2H 传输性能，并生成结果图。

```bash
bash benchmark/tensor_xfer/tensor_xfer_benchmark.sh
```

用 `--direction h2d` 或 `--direction d2h` 只跑单个方向，用 `--methods` 只跑部分方法（`cuda`、`batch`、`triton`、`iaxl`）：

```bash
bash benchmark/tensor_xfer/tensor_xfer_benchmark.sh --direction h2d --methods iaxl cuda
```

`--ranks N` 为每个 TP rank 启动一个进程（rank `r` 使用 GPU `r`，绑定方式与 KVStore 测试相同），并报告各 rank 的平均值。

所有生成的文件都放在 `/_data/tensor_xfer_benchmark`，可用 `--output-dir` 修改。

加上 `--flamegraph` 可使用 `perf record` 采样。perf 通过 control FIFO 控制，因此只采集计时迭代（不含 warmup），并覆盖进程的所有线程，包括 IAXL DSA 的原生工作线程。运行后会生成火焰图 SVG、供 `flamegraph.pl` 或 speedscope 使用的 `.folded` 文件，并保留原始 `perf.data` 以供 `perf report` 分析。

```bash
bash benchmark/tensor_xfer/tensor_xfer_benchmark.sh --flamegraph tensor_xfer_flame.svg
```

要求容器内已安装 `perf`，且宿主机 `kernel.perf_event_paranoid <= 2`。二进制文件未保留帧指针时可用 `--flamegraph-call-graph dwarf`，`--flamegraph-freq` 用于调整采样频率。采样会干扰计时，因此仅用于分析，不要用于上报性能数据。

## DSA <-> GPU 内存拷贝

测试 Intel DSA 在主机 DDR 与 GPU 显存之间做 memmove 的吞吐和延迟（H2D 和 D2H），DSA 数量从 1 到 N、GPU 数量从 1 到 M 逐步增加，并以 CUDA copy engine（CE）作为基线。GPU 显存通过 GDRCopy pin 住并映射到进程地址空间，DSA 经 PCIe（通过 IOMMU SVA 的 peer-to-peer）直接读写 GPU BAR。源码是 `benchmark/dsa/dsa_gpu/` 下一个独立的 C 程序，不依赖仓库其他部分。

前置条件（宿主机）：

- 内核启动参数包含 `intel_iommu=on,sm_on`（`tools/setup_kernel_cmdline.sh`）。
- 已加载 GDRCopy 驱动，即 `/dev/gdrdrv` 存在（`tools/install_gdr_driver.sh`）；已安装 GDRCopy 库（`gdrapi.h`、`libgdrapi.so`）和 `libnuma` 头文件。GDRCopy 未安装到系统目录时设置 `GDRCOPY_HOME`，例如指向含 `include/` 和 `src/libgdrapi.so` 的编译目录。
- 每个 DSA 上配置一个 `block_on_fault=1` 的 dedicated user WQ：`sudo tools/setup_dsa.sh 1`。WQ 必须空闲，dedicated WQ 只允许一个 client。
- 生成报告需要 Python 3 及 `matplotlib`、`numpy`。

在仓库根目录以 root 运行（容器内外均可，只要能看到这些设备）：

```bash
sudo bash benchmark/dsa/dsa_gpu/03_dsa_gpu_benchmark.sh            # 默认 --full：全部 1..N DSA x 1..M GPU 组合，8 x 8 约 40 分钟
sudo bash benchmark/dsa/dsa_gpu/03_dsa_gpu_benchmark.sh --quick    # 约 3 分钟，只测角点，没有热力图
```

脚本按执行顺序编号。`03_dsa_gpu_benchmark.sh` 会自动调用其他步骤，只运行它即可；其他脚本也可以单独运行：

| 步骤 | 脚本 | 作用 |
| --- | --- | --- |
| 01 | `01_build.sh` | 编译 `benchmark/dsa/dsa_gpu/build/dsa_gpu_bench` |
| 02 | `02_topology.py` | 检查 DSA WQ，输出 DSA / GPU 的扩展顺序 |
| 03 | `03_dsa_gpu_benchmark.sh` | 依次执行 01、02、测试和 04 |
| 04 | `04_report.py --output-dir <dir>` | 由 `results.csv` 生成 `report.html` |

`--quick` 包括 QD=1 延迟（DSA 对比 CE）、1 个 DSA 到 1 个 GPU、全部 DSA 到全部 GPU，以及 CE 在 1 个和全部 GPU 上的结果，数据块 1 KB 到 1 MB。`--full`（默认）额外覆盖所有 DSA x GPU 组合以及 CE 在 1..M 个 GPU 上的结果；支持断点续跑，用 `--output-dir <中断的结果目录>` 重跑会跳过已完成的点。

默认使用全部 DSA，按 NUMA 节点交替排序；GPU 先按 NUMA 节点、再按 PCIe switch 交替排序，使每一步都加入最空闲的资源。每个 DSA 只服务同一 NUMA 节点上的 GPU；本节点没有 DSA 的 GPU 由所有 DSA 共同服务。可用 `--dsas 0,8`、`--gpus 0,4`、`--sizes 4,64,1024`（KB）、`--qd 32`、`--wq 0` 修改顺序或参数。

该目录自包含，可单独拷贝到其他位置使用：二进制输出到目录内的 `build/`，每次运行的结果输出到目录内新建的 `results_<日期>_<时间>/`，不会混在一起，可用 `--output-dir` 修改：

| 文件 | 内容 |
| --- | --- |
| `report.html` | 自包含报告：测试环境与方法（拓扑等）、#DSA x #GPU 总吞吐热力图（`--quick` 时没有）；其他数据见 `results.csv` |
| `results.csv` | 每行对应一个（测试、方向、块大小）：总 GB/s、平均/p50/p99 延迟（ns）、每 GPU GB/s |
| `sysinfo.txt` | CPU、内核启动参数、带 NUMA 节点和 PCIe 上行口的 GPU/DSA 列表、`nvidia-smi topo -m` |
| `run.log` | 执行的命令和测试输出，包括每对（DSA, GPU）的数据校验 |

如需在其他机器上生成报告，拷贝输出目录后运行 `python3 benchmark/dsa/dsa_gpu/04_report.py --output-dir <dir>`。也可直接运行二进制，参见 `benchmark/dsa/dsa_gpu/build/dsa_gpu_bench --help`。

参考数据（2x Xeon 6767P + 8x RTX 6000D，每两个 GPU 共享一个 PCIe Gen5 x16 switch 上行口）：1 个 DSA 到 1 个 GPU 两个方向在 4 KB 约 20.6 GB/s、1 MB 约 44.5 GB/s；8 个 DSA 到 8 个 GPU 在 1 MB 约 178 GB/s，受限于 4 个 switch 上行口。
