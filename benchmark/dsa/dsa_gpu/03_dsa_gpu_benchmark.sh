#!/usr/bin/env bash
# DSA <-> GPU memory copy benchmark: build, check the environment, run, and render an HTML report.
#
# Usage: sudo bash 03_dsa_gpu_benchmark.sh [--full | --quick] [options]
#   --full               every 1..N DSAs x 1..M GPUs combination (~30 s each; 8x8 takes ~40 min), resumable (default)
#   --quick              ~3 min: QD=1 latency, 1 DSA -> 1 GPU, all DSAs -> all GPUs, CUDA copy-engine baseline; no heatmaps
#   --dsas LIST          DSA ids in scaling order (default: all usable DSAs, alternating NUMA nodes)
#   --gpus LIST          GPU ids in scaling order (default: all GPUs, alternating NUMA nodes, then PCIe switches)
#   --sizes LIST         block sizes in KiB (default 1,2,4,...,1024)
#   --qd N               descriptors in flight per DSA (default 32)
#   --wq N               WQ index on every DSA, /dev/dsa/wq<dsa>.<N> (default 0)
#   --output-dir DIR     results, logs and report (default: new <this dir>/results_<date>_<time> per run)
#   --skip-build         reuse the existing binary
#   --no-report          do not render report.html
# Requires root (DSA dedicated WQs and gdrdrv). To resume an interrupted run, pass its --output-dir: finished points are skipped.
# sudo resets PATH, so to render the report with your own (e.g. conda) Python that has matplotlib:
#   sudo PYTHON=$(which python3) bash 03_dsa_gpu_benchmark.sh
# Under sudo, build/ and the results directory are handed back to the calling user at the end.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
BIN=${OUT:-$SCRIPT_DIR/build/dsa_gpu_bench}

MODE=full DSAS="" GPUS="" SIZES="1,2,4,8,16,32,64,128,256,512,1024" QD=32 WQ=0
OUTDIR=$SCRIPT_DIR/results_$(date +%Y%m%d_%H%M%S) BUILD=1 REPORT=1
while (($#)); do
    case "$1" in
        --quick) MODE=quick; shift ;;
        --full) MODE=full; shift ;;
        --dsas) DSAS=$2; shift 2 ;;
        --gpus) GPUS=$2; shift 2 ;;
        --sizes) SIZES=$2; shift 2 ;;
        --qd) QD=$2; shift 2 ;;
        --wq) WQ=$2; shift 2 ;;
        --output-dir) OUTDIR=$2; shift 2 ;;
        --skip-build) BUILD=0; shift ;;
        --no-report) REPORT=0; shift ;;
        -h | --help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
PY=${PYTHON:-python3}

# files created as root under this directory would otherwise be left unwritable for the user who ran sudo
give_back() {
    [[ -n ${SUDO_USER:-} && $SUDO_USER != root ]] || return 0
    local p
    for p in "$OUTDIR" "$(dirname "$BIN")"; do
        [[ -e $p && $(realpath "$p") == "$SCRIPT_DIR"/* ]] && chown -R "$SUDO_USER": "$p"
    done
    return 0
}
trap give_back EXIT

# ---- environment checks
[[ $EUID -eq 0 ]] || die "run as root (DSA dedicated WQs and /dev/gdrdrv need it), e.g. sudo bash $0"
[[ -c /dev/gdrdrv ]] || die "/dev/gdrdrv missing: load the GDRCopy driver (sudo tools/install_gdr_driver.sh, then modprobe gdrdrv)"
ldconfig -p | grep -q 'libcuda.so.1' || die "libcuda.so.1 not found (NVIDIA driver)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
grep -q 'sm_on' /proc/cmdline ||
    echo "WARNING: kernel cmdline lacks intel_iommu=on,sm_on; DSA needs scalable mode (SVA) to address user memory" >&2

mkdir -p "$OUTDIR"
CSV=$OUTDIR/results.csv
LOG=$OUTDIR/run.log

if ((BUILD)) || [[ ! -x $BIN ]]; then
    OUT=$BIN bash "$SCRIPT_DIR/01_build.sh"
fi

topo=$("$PY" "$SCRIPT_DIR/02_topology.py" --wq "$WQ" --sysinfo "$OUTDIR/sysinfo.txt") || exit 1
eval "$topo"
DSAS=${DSAS:-$DSAS_DETECTED}
GPUS=${GPUS:-$GPUS_DETECTED}
IFS=, read -r -a DSA_LIST <<<"$DSAS"
IFS=, read -r -a GPU_LIST <<<"$GPUS"
ND=${#DSA_LIST[@]} NG=${#GPU_LIST[@]}
NSIZES=$(tr ',' '\n' <<<"$SIZES" | grep -c .)
echo "DSAs ($ND): ${DSA_LIST[*]}"
echo "GPUs ($NG): ${GPU_LIST[*]}"
echo "output: $OUTDIR (log: $LOG)"

join() { local IFS=,; echo "$*"; }
run() {  # tag args...; skips a tag that already has every row
    local tag=$1 rows=$((2 * NSIZES))
    shift
    if [[ -f $CSV ]] && (($(grep -c "^$tag," "$CSV" || true) >= rows)); then
        return
    fi
    [[ -f $CSV ]] && sed -i "/^$tag,/d" "$CSV"
    echo "$(date +%T) $tag $*" | tee -a "$LOG"
    "$BIN" --csv "$CSV" --tag "$tag" --wq "$WQ" --sizes "$SIZES" --dir both "$@" >>"$LOG" 2>&1 ||
        die "$tag failed, see $LOG"
}

# first GPU on the same NUMA node as the first DSA, for the latency runs
d0=${DSA_LIST[0]}
d0_node=$(cat "/sys/bus/dsa/devices/dsa$d0/numa_node")
g_local=${GPU_LIST[0]}
for g in "${GPU_LIST[@]}"; do
    bdf=$(nvidia-smi -i "$g" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f')
    if [[ $(cat "/sys/bus/pci/devices/${bdf: -12}/numa_node") == "$d0_node" ]]; then
        g_local=$g
        break
    fi
done

echo "$(date +%T) START mode=$MODE" >>"$LOG"
run "lat_dsa${d0}_gpu${g_local}" --mode dsalat --dsas "$d0" --gpus "$g_local" --dur 0.5 --warm 0.1
run "lat_ce_gpu${g_local}" --mode celat --gpus "$g_local" --dur 0.5 --warm 0.1
if [[ $MODE == quick ]]; then
    run ce_g1 --mode ce --gpus "${GPU_LIST[0]}" --dur 1.0 --warm 0.3
    run "ce_g$NG" --mode ce --gpus "$GPUS" --dur 1.0 --warm 0.3
    run n1_g1 --mode dsa --dsas "${DSA_LIST[0]}" --gpus "${GPU_LIST[0]}" --qd "$QD" --dur 1.0 --warm 0.3
    run "n${ND}_g${NG}" --mode dsa --dsas "$DSAS" --gpus "$GPUS" --qd "$QD" --dur 1.0 --warm 0.3
else
    for ((ng = 1; ng <= NG; ng++)); do
        run "ce_g$ng" --mode ce --gpus "$(join "${GPU_LIST[@]:0:ng}")" --dur 1.0 --warm 0.3
    done
    for ((nd = 1; nd <= ND; nd++)); do
        for ((ng = 1; ng <= NG; ng++)); do
            run "n${nd}_g${ng}" --mode dsa --dsas "$(join "${DSA_LIST[@]:0:nd}")" \
                --gpus "$(join "${GPU_LIST[@]:0:ng}")" --qd "$QD" --dur 1.0 --warm 0.3
        done
    done
fi
echo "$(date +%T) DONE" >>"$LOG"
grep -h "^verify" "$LOG" | sort -u | grep -c "h2d ok d2h ok" | xargs -I{} echo "verified (DSA, GPU) pairs: {} (each H2D + D2H)"

if ((REPORT)); then
    if "$PY" -c 'import matplotlib, numpy' 2>/dev/null; then
        "$PY" "$SCRIPT_DIR/04_report.py" --output-dir "$OUTDIR"
    else
        echo "WARNING: $PY has no matplotlib/numpy, report skipped. Render it as your user (no sudo needed):" >&2
        echo "    python3 $SCRIPT_DIR/04_report.py --output-dir $OUTDIR" >&2
        echo "or next time: sudo PYTHON=\$(which python3) bash $0 ..." >&2
    fi
fi
