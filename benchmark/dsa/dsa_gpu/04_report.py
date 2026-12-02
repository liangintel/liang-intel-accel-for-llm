#!/usr/bin/env python3
"""Render <output-dir>/results.csv of 03_dsa_gpu_benchmark.sh into a self-contained report.html."""
import argparse
import base64
import csv
import glob
import html
import io
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9,
                     "axes.titlesize": 10, "legend.fontsize": 8})
DIRS = [("h2d", "H2D (DDR -> GPU memory)"), ("d2h", "D2H (GPU memory -> DDR)")]
CSS = """body{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f5f6f8;color:#222;font-size:14px}
.wrap{max-width:1280px;margin:0 auto;padding:20px 32px;background:#fff}
h1{color:#0068b5;border-bottom:3px solid #0068b5;font-size:24px}h2{border-left:5px solid #0068b5;padding-left:10px;font-size:19px;margin-top:32px}
h3{font-size:15px}pre{background:#f0f0f0;padding:8px;font-size:11px;overflow-x:auto}
img{max-width:100%}.note{background:#fff8e1;border-left:4px solid #ffb300;padding:8px 12px;font-size:13px}"""


def size_label(b):
    return f"{b >> 20}MB" if b >= 1 << 20 else f"{b >> 10}KB" if b >= 1024 else f"{b}B"


def img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


class Report:
    def __init__(self, outdir):
        self.outdir = outdir
        self.rows = []
        with open(os.path.join(outdir, "results.csv")) as f:
            for r in csv.DictReader(f):
                if r["tag"] == "tag":  # header repeated by concatenated runs
                    continue
                for k in ("ndsa", "ngpu", "block", "qd", "cross_pairs", "p50_ns", "p99_ns"):
                    r[k] = int(float(r[k]))
                r["gbps"], r["avg_ns"] = float(r["gbps"]), float(r["avg_ns"])
                r["per"] = {int(g[1:]): float(v) for g, v in (kv.split(":") for kv in r["per_gpu"].split("|") if ":" in kv)}
                self.rows.append(r)
        self.idx = {(r["tag"], r["dir"], r["block"]): r for r in self.rows}
        self.blocks = sorted({r["block"] for r in self.rows})
        grid = [(int(m.group(1)), int(m.group(2))) for t in {r["tag"] for r in self.rows}
                if (m := re.fullmatch(r"n(\d+)_g(\d+)", t))]
        self.nd = max((d for d, _ in grid), default=0)
        self.ng = max((g for _, g in grid), default=0)
        self.full = len(grid) > 2

    def get(self, tag, d, b, key="gbps"):
        r = self.idx.get((tag, d, b))
        return r[key] if r else None

    # ---------------------------------------------------------------- sections
    def sec_env(self):
        s = "<h2 id='env'>Environment and method</h2>"
        p = os.path.join(self.outdir, "sysinfo.txt")
        if os.path.exists(p):
            s += f"<pre>{html.escape(open(p).read())}</pre>"
        s += """<ul>
<li>GPU memory is allocated with cuMemAlloc, pinned and mapped into the process with GDRCopy (gdr_pin_buffer + gdr_map).
DSA memmove descriptors copy between host DDR and the mapped BAR address (PCIe peer-to-peer through IOMMU SVA), without the GPU copy engine or a CPU copy.</li>
<li>One dedicated WQ and one submitting thread per DSA (pinned to the DSA's NUMA node), QD descriptors in flight per DSA.
Each DSA serves the selected GPUs on its own NUMA node in round-robin; GPUs without a same-node DSA are served by every DSA (cross_pairs counts such pairs).</li>
<li>Every (DSA, GPU) pair is verified with a 1 MiB H2D and D2H copy (read back with cuMemcpy) before each run.</li>
<li>Throughput counts bytes completed in the measurement window; loaded latency is submit → completion seen by polling; unloaded latency is one synchronous descriptor (QD=1).
H2D completions are posted writes, so they do not guarantee the data already reached GPU memory.</li>
<li>CE baseline: CUDA copy engine (cuMemcpyHtoDAsync/DtoHAsync, pinned host memory on the GPU's node, 4 streams per GPU); CE latency with synchronous cuMemcpy.</li></ul>"""
        return s

    def heat(self, d, b):
        m = np.full((self.nd, self.ng), np.nan)
        for nd in range(1, self.nd + 1):
            for ng in range(1, self.ng + 1):
                v = self.get(f"n{nd}_g{ng}", d, b)
                if v is not None:
                    m[nd - 1, ng - 1] = v
        return m

    def sec_heatmaps(self):
        s = "<h2 id='heat'>Total throughput heatmaps: #DSA x #GPU</h2>"
        if not self.full:
            return s + "<p class='note'>Needs the full DSA x GPU sweep: rerun 03_dsa_gpu_benchmark.sh without --quick.</p>"
        sel = [b for b in (4096, 65536, 1 << 20) if b in self.blocks] or self.blocks[:3]
        s += "<p>Rows: number of DSAs, columns: number of GPUs (in the scaling order shown in sysinfo); cells: total GB/s over all GPUs.</p>"
        for d, dn in DIRS:
            fig, axs = plt.subplots(1, len(sel), figsize=(6 * len(sel), 5), squeeze=False)
            for i, b in enumerate(sel):
                m, a = self.heat(d, b), axs[0][i]
                im = a.imshow(m, origin="lower", cmap="viridis")
                for x in range(self.ng):
                    for y in range(self.nd):
                        if not np.isnan(m[y, x]):
                            a.text(x, y, f"{m[y, x]:.0f}", ha="center", va="center", fontsize=7,
                                   color="w" if m[y, x] < np.nanmax(m) * 0.6 else "k")
                a.set_xticks(range(self.ng), range(1, self.ng + 1))
                a.set_yticks(range(self.nd), range(1, self.nd + 1))
                a.set_xlabel("# GPU")
                a.set_ylabel("# DSA")
                a.set_title(f"{dn}, block {size_label(b)}")
                fig.colorbar(im, ax=a, shrink=0.8)
            s += f"<h3 id='heat_{d}'>{dn}</h3>" + img(fig)
        return s

    def render(self):
        body = "<h1>DSA &lt;-&gt; GPU memory copy benchmark</h1>" + self.sec_env() + self.sec_heatmaps()
        out = os.path.join(self.outdir, "report.html")
        with open(out, "w") as f:
            f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>DSA-GPU benchmark</title><style>{CSS}</style>"
                    f"</head><body><div class='wrap'>{body}</div></body></html>")
        print("wrote", out)


def latest_run(base):
    runs = sorted(glob.glob(os.path.join(base, "results*", "results.csv")))
    return os.path.dirname(runs[-1]) if runs else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", help="directory with results.csv written by 03_dsa_gpu_benchmark.sh "
                    "(default: the newest results_<date>_<time> in this directory)")
    d = ap.parse_args().output_dir or latest_run(os.path.dirname(os.path.abspath(__file__))) or "."
    if not os.path.exists(os.path.join(d, "results.csv")):
        d = latest_run(d) or d
    if not os.path.exists(os.path.join(d, "results.csv")):
        sys.exit(f"ERROR: no results.csv in {d}; run 03_dsa_gpu_benchmark.sh first, or pass --output-dir <its output dir>")
    Report(d).render()
