#!/usr/bin/env python3
"""Discover DSA devices and GPUs, check the DSA work queues, and print the scaling order.

Prints two shell assignments (DSAS_DETECTED=..., GPUS_DETECTED=...) on stdout; diagnostics go to stderr.
With --sysinfo FILE, also records the host / DSA / GPU / PCIe topology used by the report.
With --check, only checks that DSA is ready for user-space use and reports what is missing.
"""
import argparse
import glob
import os
import subprocess
import sys

DSA_SYSFS = "/sys/bus/dsa/devices"
DSA_PCI_IDS = {"0x0b25", "0x11fb", "0x1212"}  # SPR/EMR/GNR, GNR-D, DMR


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


def dsa_devices():
    return sorted((d for d in glob.glob(f"{DSA_SYSFS}/dsa*") if os.path.basename(d)[3:].isdigit()),
                  key=lambda d: int(os.path.basename(d)[3:]))


def check_platform():
    """(errors, warnings) for the platform pieces DSA user-space access depends on, each with a fix hint."""
    errs, warns = [], []
    pci = [p for p in glob.glob("/sys/bus/pci/devices/*")
           if read(f"{p}/vendor") == "0x8086" and read(f"{p}/device") in DSA_PCI_IDS]
    if not pci:
        return ["no DSA PCI device: the CPU has no DSA, or DSA / VT-d is disabled in BIOS"], warns

    cmdline = read("/proc/cmdline").split()
    intel_iommu = ",".join(a.split("=", 1)[1] for a in cmdline if a.startswith("intel_iommu=")).split(",")
    if "off" in intel_iommu or "iommu=off" in cmdline:
        errs.append("IOMMU is disabled on the kernel command line (intel_iommu=off / iommu=off); "
                    "boot with intel_iommu=on,sm_on (tools/setup_kernel_cmdline.sh)")
    elif not glob.glob("/sys/class/iommu/*"):
        errs.append("IOMMU is not active: enable VT-d in BIOS and boot with intel_iommu=on,sm_on "
                    "(tools/setup_kernel_cmdline.sh)")
    elif "sm_on" not in intel_iommu:
        warns.append("kernel command line has no intel_iommu=...sm_on: DSA user-space access needs IOMMU "
                     "scalable mode (fine if the kernel enables it by default)")

    unbound = [os.path.basename(p) for p in pci if not os.path.exists(f"{p}/driver")]
    if not os.path.isdir(DSA_SYSFS) or unbound:
        errs.append(f"idxd driver not loaded or not bound (unbound DSA PCI devices: {' '.join(unbound) or 'all'}): "
                    "sudo modprobe idxd, then check dmesg | grep idxd")
    nopasid = [os.path.basename(d) for d in dsa_devices() if read(f"{d}/pasid_enabled") == "0"]
    if nopasid:
        errs.append(f"user PASID (SVA) not enabled on {' '.join(nopasid)}: needs intel_iommu=on,sm_on and a kernel "
                    "with CONFIG_INTEL_IDXD_SVM; see dmesg | grep idxd")
    return errs, warns


def find_dsas(wq):
    devs, problems = {}, []
    for d in dsa_devices():
        name = os.path.basename(d)
        i = int(name[3:])
        q = f"{d}/wq{i}.{wq}"
        node = f"/dev/dsa/wq{i}.{wq}"
        state, mode = read(f"{q}/state"), read(f"{q}/mode")
        if state != "enabled" or mode != "dedicated":
            problems.append(f"{name}: wq{i}.{wq} is {state or 'missing'}/{mode or '-'} (need enabled + dedicated)")
            continue
        if read(f"{q}/type") != "user":
            problems.append(f"{name}: wq{i}.{wq} has type '{read(f'{q}/type')}' (need user)")
            continue
        if read(f"{q}/block_on_fault") != "1":
            problems.append(f"{name}: wq{i}.{wq} has block_on_fault=0 (need 1)")
            continue
        if not os.path.exists(node):
            problems.append(f"{name}: {node} missing (WQ not bound to the user driver)")
            continue
        if not os.access(node, os.R_OK | os.W_OK):
            problems.append(f"{name}: no permission to open {node} (run as root)")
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
    ap.add_argument("--check", action="store_true", help="only check DSA readiness")
    args = ap.parse_args()

    errs, warns = check_platform()
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit("ERROR: DSA is not ready for user-space use, see above")
    dsas, problems = find_dsas(args.wq)
    for p in problems:
        print(f"WARNING: {p}", file=sys.stderr)
    if not dsas:
        if problems and all("no permission" in p for p in problems):
            sys.exit("ERROR: the DSA WQs are ready but need root: run with sudo")
        sys.exit(f"ERROR: no usable DSA WQ found (need /dev/dsa/wq<N>.{args.wq}: dedicated, user, block_on_fault=1);"
                 f" configure with: sudo tools/setup_dsa.sh {args.wq + 1}")
    if args.check:
        print(f"DSA ready: {len(dsas)} usable WQ(s): " + " ".join(f"wq{i}.{args.wq}" for i in sorted(dsas)),
              file=sys.stderr)
        return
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
