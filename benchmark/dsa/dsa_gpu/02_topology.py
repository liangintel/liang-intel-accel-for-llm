#!/usr/bin/env python3
"""Discover DSA devices and GPUs, check the DSA work queues, and print the scaling order.

Prints two shell assignments (DSAS_DETECTED=..., GPUS_DETECTED=...) on stdout; diagnostics go to stderr.
With --sysinfo FILE, also records the host / DSA / GPU / PCIe topology used by the report.
"""
import argparse
import glob
import os
import subprocess
import sys

DSA_SYSFS = "/sys/bus/dsa/devices"


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def interleave(groups):
    """Round-robin over the groups (dict of lists) in key order."""
    lists = [list(v) for _, v in sorted(groups.items())]
    out = []
    while any(lists):
        for lst in lists:
            if lst:
                out.append(lst.pop(0))
    return out


def find_dsas(wq):
    devs, problems = {}, []
    for d in sorted(glob.glob(f"{DSA_SYSFS}/dsa*")):
        name = os.path.basename(d)
        if not name[3:].isdigit():
            continue
        i = int(name[3:])
        q = f"{d}/wq{i}.{wq}"
        state, mode = read(f"{q}/state"), read(f"{q}/mode")
        if state != "enabled" or mode != "dedicated":
            problems.append(f"{name}: wq{i}.{wq} is {state or 'missing'}/{mode or '-'} (need enabled + dedicated)")
            continue
        if read(f"{q}/block_on_fault") != "1":
            problems.append(f"{name}: wq{i}.{wq} has block_on_fault=0 (need 1)")
            continue
        if read(f"{q}/clients", "0") not in ("", "0"):
            problems.append(f"{name}: wq{i}.{wq} is in use by another process (dedicated WQs allow one client)")
            continue
        devs[i] = int(read(f"{d}/numa_node", "0") or 0)
    return devs, problems


def find_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"ERROR: nvidia-smi failed: {e}")
    gpus = {}
    for line in out.strip().splitlines():
        idx, bus = [x.strip() for x in line.split(",")]
        bdf = bus.lower()[-12:]  # 00000000:38:00.0 -> 0000:38:00.0
        path = os.path.realpath(f"/sys/bus/pci/devices/{bdf}")
        parts = path.split("/")
        # /sys/devices/pci0000:35/0000:35:02.0/... -> the root port identifies the shared uplink
        root_port = parts[4] if len(parts) > 4 else bdf
        gpus[int(idx)] = {"bdf": bdf, "node": int(read(f"{path}/numa_node", "0") or 0), "uplink": root_port,
                          "path": path.replace("/sys/devices/", "")}
    return gpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wq", type=int, default=0)
    ap.add_argument("--sysinfo")
    args = ap.parse_args()

    dsas, problems = find_dsas(args.wq)
    for p in problems:
        print(f"WARNING: {p}", file=sys.stderr)
    if not dsas:
        sys.exit(f"ERROR: no usable DSA WQ found (need /dev/dsa/wq<N>.{args.wq}: dedicated, user, block_on_fault=1);"
                 f" configure with: sudo tools/setup_dsa.sh {args.wq + 1}")
    gpus = find_gpus()
    if not gpus:
        sys.exit("ERROR: no GPU found")

    by_node = {}
    for i, n in sorted(dsas.items()):
        by_node.setdefault(n, []).append(i)
    dsa_order = interleave(by_node)

    # alternate NUMA nodes first, then the PCIe uplinks (switches) within a node
    gpu_by_node = {}
    for n in sorted({g["node"] for g in gpus.values()}):
        by_uplink = {}
        for i, g in sorted(gpus.items()):
            if g["node"] == n:
                by_uplink.setdefault(g["uplink"], []).append(i)
        gpu_by_node[n] = interleave(by_uplink)
    gpu_order = interleave(gpu_by_node)

    if args.sysinfo:
        sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout  # noqa: E731
        with open(args.sysinfo, "w") as f:
            f.write(sh("hostname; lscpu | grep -E 'Model name|Socket|NUMA node'; uname -r; cat /proc/cmdline"))
            f.write(sh("nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,"
                       "memory.total --format=csv"))
            f.write(sh("nvidia-smi topo -m 2>/dev/null | sed -n '1,/^$/p'"))
            f.write("\nDSA (id numa pci)\n")
            for i in sorted(dsas):
                f.write(f"  dsa{i} numa={dsas[i]} {os.path.realpath(f'{DSA_SYSFS}/dsa{i}/..').split('/')[-1]}\n")
            f.write("GPU (index numa uplink-root-port sysfs-path)\n")
            for i, g in sorted(gpus.items()):
                f.write(f"  gpu{i} numa={g['node']} uplink={g['uplink']} {g['path']}\n")
            f.write(f"\nDSA order: {dsa_order}\nGPU order: {gpu_order}\n")

    print(f"DSAS_DETECTED={','.join(map(str, dsa_order))}")
    print(f"GPUS_DETECTED={','.join(map(str, gpu_order))}")


if __name__ == "__main__":
    main()
