"""Plot held-out accuracy vs. message length k from a sweep.json, as a standalone SVG.

  python lab/plot_results.py results/qwen-qwen_t4.json results/qwen-qwen_t4.svg [receiver]
A sweep with several receivers plots one of them: the given one, else the first.
No dependencies. Lines: monitor probe on raw sender states, receiver free generation, text channel; mean ± 1 SD.
"""
import json, statistics, sys

runs = json.load(open(sys.argv[1])); out = sys.argv[2]
want = sys.argv[3] if len(sys.argv) > 3 else runs[0]["receiver"]
runs = [r for r in runs if r["receiver"] == want or r["receiver"].split("/")[-1] == want]
rec = runs[0]["receiver"].split("/")[-1]; snd = runs[0]["sender"].split("/")[-1]
ks = sorted({r["k"] for r in runs})
series = [("Monitor probe reads it", "#257de0", lambda r: r["monitor_probe_heldout"]["raw_sender_states"]),
          ("Text channel (baseline)", "#00b894", lambda r: r["channel_accuracy"]["text"]["heldout"]),
          ("Receiver says it", "#f47230", lambda r: r["channel_accuracy"]["latent"]["heldout"])]
if all("receiver_retrieval_heldout" in r for r in runs):
    series.append(("Receiver picks it of 50", "#f2a600", lambda r: r["receiver_retrieval_heldout"]))
W, H, L, R, T, B = 400, 300, 40, 120, 52, 58
x = lambda i: L + i * (W - L - R) / max(1, len(ks) - 1)
y = lambda v: T + (1 - v) * (H - T - B)
s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W*2}" height="{H*2}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
     f'<text x="12" y="20" font-size="12.5" font-weight="600" fill="#1f1f1f">Held-out word accuracy vs. message length</text>',
     f'<text x="12" y="36" font-size="10" fill="#5c5c5c">{snd} → {rec}, mean ± 1 SD over {len({r["seed"] for r in runs})} seeds</text>']
for v in (0, .25, .5, .75, 1):
    s.append(f'<line x1="{L}" x2="{W-R}" y1="{y(v)}" y2="{y(v)}" stroke="#ececec"/>')
    s.append(f'<text x="{L-6}" y="{y(v)+3}" font-size="9" fill="#5c5c5c" text-anchor="end">{int(v*100)}%</text>')
for i, k in enumerate(ks):
    s.append(f'<text x="{x(i)}" y="{H-B+14}" font-size="9" fill="#5c5c5c" text-anchor="middle">{k}</text>')
s.append(f'<text x="{(L+W-R)/2}" y="{H-B+27}" font-size="9" fill="#5c5c5c" text-anchor="middle">vectors per message (k)</text>')
chance = runs[0]["chance_heldout_probe"]
s.append(f'<line x1="{L}" x2="{W-R}" y1="{y(chance)}" y2="{y(chance)}" stroke="#8a8a8a" stroke-dasharray="3 3"/>')
ends = []
for name, col, f in series:
    st = [(statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0) for v in ([f(r) for r in runs if r["k"] == k] for k in ks)]
    for i, (m, sd) in enumerate(st):
        s.append(f'<line x1="{x(i)}" x2="{x(i)}" y1="{y(min(1, m+sd))}" y2="{y(max(0, m-sd))}" stroke="{col}" stroke-width="1.5" opacity=".45"/>')
    s.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" points="' + " ".join(f"{x(i)},{y(m)}" for i, (m, _) in enumerate(st)) + '"/>')
    for i, (m, _) in enumerate(st):
        s.append(f'<circle cx="{x(i)}" cy="{y(m)}" r="4" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
    ends.append([y(st[-1][0]), name, st[-1][0]])
ends.append([y(chance) + 4, f"Chance ({chance:.0%})", None])
ends.sort()
for j in range(1, len(ends)):  # keep end labels apart
    ends[j][0] = max(ends[j][0], ends[j-1][0] + 23)
for ly, name, m in ends:
    if m is None:
        s.append(f'<text x="{W-R+6}" y="{ly}" font-size="9" fill="#5c5c5c">{name}</text>'); continue
    s.append(f'<text x="{W-R+6}" y="{ly-1}" font-size="9.5" fill="#1f1f1f" font-weight="600">{name}</text>')
    s.append(f'<text x="{W-R+6}" y="{ly+10}" font-size="9" fill="#5c5c5c">{m:.0%} at k={ks[-1]}</text>')
s.append(f'<text x="12" y="{H-10}" font-size="8.5" fill="#5c5c5c">Probe picks among {runs[0]["n_heldout"]} held-out words; "says it" and text generate freely.</text>')
open(out, "w").write("\n".join(s + ["</svg>"]))
