# DSA <-> GPU 内存拷贝测试

用 Intel DSA 在主机 DDR 与 GPU 显存之间做 memmove（H2D / D2H），测试 1..N 个 DSA、1..M 个 GPU 下的吞吐和延迟，并以 CUDA copy engine（CE）为基线。GPU 显存通过 GDRCopy 映射到进程地址空间，DSA 经 PCIe 直接读写 GPU BAR。

## 准备（每台机器一次）

```bash
sudo tools/setup_kernel_cmdline.sh     # 内核参数 intel_iommu=on,sm_on，需重启
sudo tools/install_gdr_driver.sh       # GDRCopy 驱动，确认 /dev/gdrdrv 存在
sudo tools/setup_dsa.sh 1              # 每个 DSA 配一个 dedicated WQ（block_on_fault=1）
pip install matplotlib numpy           # 生成报告用
```

还需要 NVIDIA 驱动（libcuda、nvidia-smi）、GDRCopy 库（`gdrapi.h`、`libgdrapi.so`）和 `libnuma` 头文件。上面的 `tools/` 脚本在仓库根目录下。

## 快速开始

本目录可以单独拷贝到任意位置使用，编译产物和测试结果都写在本目录下：

```bash
cd dsa_gpu
sudo bash 03_dsa_gpu_benchmark.sh           # 默认 --full：全部组合，8 DSA x 8 GPU 约 40 分钟
sudo bash 03_dsa_gpu_benchmark.sh --quick   # 约 3 分钟，只测角点，报告中没有热力图
```

编译产物在 `build/`。每次运行新建一个结果目录 `results_<日期>_<时间>/`（如 `results_20261202_103000/`），不会和旧数据混在一起；打开其中的 `report.html` 查看报告。

## 脚本说明

脚本按执行顺序编号，`03` 会自动调用 `01`、`02`、`04`，一般只需运行 `03`。

| 脚本 | 作用 | 用法 |
| --- | --- | --- |
| `01_build.sh` | 编译 `dsa_gpu_bench.c`，默认输出 `build/dsa_gpu_bench` | `bash 01_build.sh`；GDRCopy 不在系统目录时加 `GDRCOPY_HOME=<dir>`，改输出路径用 `OUT=<path>` |
| `02_topology.py` | 检查 DSA 是否就绪（DSA PCI 设备、IOMMU 与内核参数、idxd 驱动、SVA/PASID、WQ 为 dedicated/user/block_on_fault=1、`/dev/dsa` 设备节点和权限、是否空闲），探测 GPU 的 NUMA 节点和 PCIe switch，输出 DSA / GPU 的扩展顺序 | `sudo python3 02_topology.py [--check] [--wq N] [--sysinfo sysinfo.txt]`；`--check` 只做 DSA 就绪检查并提示修复方法 |
| `03_dsa_gpu_benchmark.sh` | 主入口：检查环境、编译、探测拓扑、运行测试、生成报告；中断后用 `--output-dir <原结果目录>` 重跑会跳过已完成的点 | `sudo bash 03_dsa_gpu_benchmark.sh [--full\|--quick] [选项]`，`--help` 查看全部选项 |
| `04_report.py` | 把 `results.csv` 渲染成自包含的 `report.html` | `python3 04_report.py [--output-dir <dir>]`，默认用本目录下最新的 `results_*`；可在其他机器上对拷贝来的结果目录运行 |
| `dsa_gpu_bench.c` | 测试程序本体 | `build/dsa_gpu_bench --help` |

`03_dsa_gpu_benchmark.sh` 常用选项：

| 选项 | 说明 |
| --- | --- |
| `--full` / `--quick` | 全部 DSA x GPU 组合（默认）/ 快速测试 |
| `--dsas 0,8` / `--gpus 0,4` | 指定参与测试的 DSA / GPU 及扩展顺序（默认全部，按 NUMA 节点和 PCIe switch 交替） |
| `--sizes 4,64,1024` | 数据块大小，单位 KB（默认 1..1024） |
| `--qd 32` | 每个 DSA 的在途描述符数 |
| `--wq 0` | 使用每个 DSA 上的第几个 WQ |
| `--output-dir DIR` | 输出目录（默认每次新建 `results_<日期>_<时间>/`）；指定已有目录即断点续跑 |
| `--skip-build` / `--no-report` | 跳过编译 / 不生成报告 |

## 输出文件（`results_<日期>_<时间>/`）

| 文件 | 内容 |
| --- | --- |
| `report.html` | 报告：测试环境与方法（拓扑等）、#DSA x #GPU 总吞吐热力图（`--quick` 时没有）；其他数据见 `results.csv` |
| `results.csv` | 每行一个（测试、方向、块大小）：总 GB/s、平均/p50/p99 延迟（ns）、每 GPU GB/s |
| `sysinfo.txt` | CPU、内核参数、GPU / DSA 列表及其 NUMA 节点和 PCIe 上行口 |
| `run.log` | 执行的命令和测试输出，包括每对（DSA, GPU）的数据校验结果 |

## 常见问题

- DSA 未就绪：先运行 `sudo python3 02_topology.py --check`，它会逐项检查并给出修复方法（BIOS 里的 VT-d/DSA、`intel_iommu=on,sm_on`、`modprobe idxd`、SVA、WQ 配置等）。
- `no usable DSA WQ found`：运行 `sudo tools/setup_dsa.sh 1`；若 WQ 被其他进程占用（dedicated WQ 只允许一个 client），等其结束。
- `/dev/gdrdrv missing`：运行 `sudo tools/install_gdr_driver.sh` 后 `sudo modprobe gdrdrv`。
- 报告未生成：`sudo` 会重置 PATH，用的是系统 `python3`（可能没有 matplotlib）。可用 `sudo PYTHON=$(which python3) bash 03_dsa_gpu_benchmark.sh` 指定自己的 Python（如 conda）；或测试结束后以普通用户运行 `python3 04_report.py`（默认处理最新的结果目录；通过 sudo 运行时 `build/` 和结果目录会归还给调用用户）。

参考数据（2x Xeon 6767P + 8x RTX 6000D）：1 DSA -> 1 GPU 在 4 KB 约 20.6 GB/s、1 MB 约 44.5 GB/s；8 DSA -> 8 GPU 在 1 MB 约 178 GB/s，受限于 4 个 PCIe switch 上行口。
