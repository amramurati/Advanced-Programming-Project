# Creates project graphs from the experiment results.
#!/usr/bin/env python3
"""Reads logs/ and writes the graphs and summary.md into plots/."""
import csv, math, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("plots", exist_ok=True)

# ---- read the measurements and take the median of the repeated runs ----
runs, answers = {}, {}
for r in csv.DictReader(open("logs/runs.csv")):
    key = (r["exp"], r["version"], int(r["N"]), int(r["M"]), int(r["P"]), int(r["param"]))
    runs.setdefault(key, []).append(float(r["time"]))
    answers.setdefault((r["N"], r["M"]), set()).add((r["best"], r["i"], r["j"], r["checksum"]))
for size, found in answers.items():
    if len(found) != 1:
        print("WARNING: versions disagree at size", size, found)

def rows(exp, version=None):
    """List of dicts for one experiment, sorted by version, size, P and param."""
    return [dict(version=v, N=n, M=m, P=p, param=q, time=statistics.median(t))
            for (e, v, n, m, p, q), t in sorted(runs.items())
            if e == exp and version in (None, v)]

def gcups(r):                       # billions of cells per second
    return r["N"] * r["M"] / r["time"] / 1e9

def line(data, x, y, label, style="o-"):
    plt.plot([r[x] for r in data], [y(r) for r in data], style, label=label)

def save(name, title, xlabel, ylabel, logx=False, logy=False):
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
    if logx: plt.xscale("log", base=2)
    if logy: plt.yscale("log")
    plt.grid(alpha=.3); plt.legend()
    plt.savefig(f"plots/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

base = rows("base", "seq")[0]
tseq = base["time"]
tc = tseq / (base["N"] * base["M"])             # time for one cell

# ---- 1. OpenMP speedup and tile size ----
for v in ("omp_diag", "omp_tiled"):
    line(rows("omp", v), "P", lambda r: tseq / r["time"], v)
threads = sorted({r["P"] for r in rows("omp")})
plt.plot(threads, threads, "k--", label="ideal")
save("1_openmp_speedup", "OpenMP speedup", "threads", "speedup over sequential")

line(rows("tile"), "param", gcups, "omp_tiled")
save("1b_openmp_tile", "OpenMP tile size", "tile size T", "GCUPS", logx=True)

# ---- 2. ping-pong: fit time = alpha + beta*bytes (smallest relative error) ----
pp = [(int(r["bytes"]), float(r["seconds"])) for r in csv.DictReader(open("logs/pingpong.csv"))]
u = [1 / t for n, t in pp]
w = [n / t for n, t in pp]
suu, sww = sum(x * x for x in u), sum(x * x for x in w)
suw = sum(a * b for a, b in zip(u, w))
det = suu * sww - suw * suw
alpha = (sum(u) * sww - sum(w) * suw) / det     # latency
beta = (sum(w) * suu - sum(u) * suw) / det      # time per byte

sizes = [n for n, t in pp]
plt.plot(sizes, [t for n, t in pp], "o", label="measured")
plt.plot(sizes, [alpha + beta * n for n in sizes], label="fit alpha + beta n")
save("2_pingpong", "Ping-pong", "message size n (bytes)", "one-way time (s)", logx=True, logy=True)

# ---- 3. MPI model: predicted time for each block height Bh ----
bh = sorted(rows("bh"), key=lambda r: r["param"])
N, M, P = bh[0]["N"], bh[0]["M"], bh[0]["P"]

def model(Bh):
    blocks = math.ceil(N / Bh)
    compute = (N + (P - 1) * Bh) * (M / P) * tc
    send = (blocks + P - 2) * (alpha + beta * 4 * (Bh + 1)) if P > 1 else 0
    return compute + send

line(bh, "param", lambda r: r["time"], "measured")
line(bh, "param", lambda r: model(r["param"]), "predicted", "s--")
save("3_model_Bh", f"T(Bh), N={N}, M={M}, P={P}", "block height Bh", "time (s)", logx=True)

info = [f"t_c = {tc:.4e} s/cell", f"alpha = {alpha:.4e} s", f"beta = {beta:.4e} s/byte"]
if P > 1:
    best_bh = math.sqrt(N * alpha / ((P - 1) * (M * tc / P + 4 * beta)))
    info.append(f"predicted Bh* = {best_bh:.1f}  (P={P})")
info.append(f"best measured Bh = {min(bh, key=lambda r: r['time'])['param']}")

# ---- 4. MPI strong and weak scaling ----
_, axes = plt.subplots(1, 2, figsize=(11, 4))
scaling = ["| experiment | P | time (s) | speedup | efficiency |", "|---|---|---|---|---|"]
for ax, exp in zip(axes, ("strong", "weak")):
    data = sorted(rows(exp), key=lambda r: r["P"])
    procs = [r["P"] for r in data]
    speed = []
    for r in data:
        ratio = data[0]["time"] / r["time"]
        s = ratio if exp == "strong" else ratio * r["P"]     # weak = scaled speedup
        speed.append(s)
        scaling.append(f"| {exp} | {r['P']} | {r['time']:.4f} | {s:.2f} | {s / r['P']:.2f} |")
    ax.plot(procs, speed, "o-", label="speedup")
    ax.plot(procs, procs, "k--", label="ideal")
    ax.set_title(exp + " scaling"); ax.set_xlabel("ranks P"); ax.grid(alpha=.3); ax.legend()
plt.savefig("plots/4_mpi_scaling.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- 5. CUDA (only if GPU results exist) ----
if rows("cudatile"):
    for v in ("cuda_tiled", "cuda_opt"):
        line(rows("cudatile", v), "param", gcups, v)
    plt.axhline(gcups(rows("cudacmp", "cuda_naive")[0]), color="k", ls="--", label="cuda_naive")
    save("5_cuda", "CUDA", "tile size T", "GCUPS", logx=True, logy=True)

# ---- 6. summary tables ----
final = rows("summary")
ref = rows("summary", "seq")[0]["time"]
table = ["| version | N=M | P/threads | time (s) | GCUPS | speedup |", "|---|---|---|---|---|---|"]
table += [f"| {r['version']} | {r['N']} | {r['P']} | {r['time']:.3f} | {gcups(r):.3f} | {ref / r['time']:.2f} |"
          for r in final]
hybrid = ["| hybrid comparison | cores | time (s) |", "|---|---|---|"]
hybrid += [f"| {r['version']} | {r['P']} | {r['time']:.4f} |" for r in rows("hybrid")]

parts = ["\n".join("- " + s for s in info), "\n".join(table), "\n".join(scaling), "\n".join(hybrid)]
text = "\n\n".join(parts) + "\n"
open("plots/summary.md", "w").write(text)
print(text)
