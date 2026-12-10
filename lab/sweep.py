"""Run the lab over receivers x message lengths x seeds, then print a mean ± std table.

  python lab/sweep.py                         # full sweep (GPU)
  python lab/sweep.py --tiny --steps 5        # offline smoke test
  python lab/sweep.py --receivers Qwen/Qwen2.5-0.5B-Instruct --ks 4 --adapter mlp --hides 0 1 3 10   # hiding experiment
Writes logs/sweep/<receiver>_k<k>_s<seed>/report.json, logs/sweep.json, logs/sweep.md.
"""
import argparse, json, statistics, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sender", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--receivers", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"])
ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--tiny", action="store_true")
ap.add_argument("--logs", default="logs")
ap.add_argument("--adapter", choices=["linear", "mlp"], default="linear")
ap.add_argument("--hides", nargs="+", type=float, default=[0.0], help="adversarial weights to sweep, e.g. 0 1 3")
a = ap.parse_args()
lab = Path(__file__).parent / "neuralese_lab.py"
out = Path(a.logs); out.mkdir(parents=True, exist_ok=True); runs = []

for r in (["tiny"] if a.tiny else a.receivers):
    for k in a.ks:
        for h in a.hides:
            for s in a.seeds:
                d = out / "sweep" / (f"{r.split('/')[-1]}_k{k}_s{s}" + (f"_hide{h:g}" if h else "") + ("_mlp" if a.adapter == "mlp" else ""))
                cmd = [sys.executable, str(lab), "--k", str(k), "--seed", str(s), "--steps", str(a.steps), "--logs", str(d), "--hide", str(h), "--adapter", a.adapter]
                cmd += ["--tiny"] if a.tiny else ["--sender", a.sender, "--receiver", r]
                if (d / "report.json").exists():  # resume: keep finished runs, rerun only what's missing
                    runs.append(json.loads((d / "report.json").read_text())); print("== done", d, flush=True); continue
                print(">>", " ".join(cmd), flush=True)
                if subprocess.run(cmd).returncode:  # keep going: one failed config shouldn't lose the rest
                    print("!! failed", d, flush=True); continue
                rep = json.loads((d / "report.json").read_text())
                runs.append(rep); print("REPORT", json.dumps(rep), flush=True)

metrics = {"latent_heldout": lambda r: r["channel_accuracy"]["latent"]["heldout"],
           "text_heldout": lambda r: r["channel_accuracy"]["text"]["heldout"],
           "probe_raw": lambda r: r["monitor_probe_heldout"]["raw_sender_states"],
           "probe_adapted": lambda r: r["monitor_probe_heldout"]["adapted_vectors"],
           "probe_mlp": lambda r: r["monitor_probe_heldout"].get("adapted_vectors_mlp", float("nan")),
           "probe_control": lambda r: r["monitor_probe_heldout"]["control_shuffled_labels"],
           "logit_lens": lambda r: r["monitor_logit_lens_heldout"],
           "receiver_pick": lambda r: r.get("receiver_retrieval_heldout", float("nan"))}
groups = {}
for r in runs:
    groups.setdefault((r["receiver"], r.get("adapter", "linear"), r["k"], r.get("hide", 0.0)), []).append(r)
fmt = lambda v: f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
lines = ["| receiver | adapter | k | hide | seeds | " + " | ".join(metrics) + " |", "|" + "---|" * (len(metrics) + 5)]
for (rec, ad, k, h), rs in sorted(groups.items()):
    lines.append(f"| {rec.split('/')[-1]} | {ad} | {k} | {h:g} | {len(rs)} | " + " | ".join(fmt([f(r) for r in rs]) for f in metrics.values()) + " |")
table = "\n".join(lines)
(out / "sweep.json").write_text(json.dumps(runs, indent=1)); (out / "sweep.md").write_text(table + "\n")
print("\nTABLE\n" + table)
