"""fig10: request-component ablations (N88): change in gold log-probability by component and dataset."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((ROOT / "experiments" / "results" / "components_r8.csv").open(encoding="utf-8")))
D = {(r["dataset"], r["tech"].removeprefix("R8_" + r["dataset"] + "_")): float(r["d_logp"]) for r in rows}
DS = [("b77_20", "Banking77-20"), ("tweetfin", "Financial tweets"), ("cfpb", "CFPB complaints")]
ARMS = [("A_add_what", "description: what"), ("A_add_when", "description: when to select"), ("A_add_cues", "description: cues"),
        ("A_add_not_for", "description: not for"), ("A_all_str", "description: all four"),
        ("B_add_role", "instruction: persona"), ("B_add_domain", "instruction: domain line"), ("B_add_rules", "instruction: tie-break rule"),
        ("B_add_format", "instruction: answer format"), ("B_add_priors", "instruction: class priors"), ("B_all", "instruction: all five")]
M = np.array([[D[(d, a)] for d, _ in DS] for a, _ in ARMS])
fig, ax = plt.subplots(figsize=(6.2, 4.6))
im = ax.imshow(M, cmap="RdBu", vmin=-0.2, vmax=0.2, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in DS], fontsize=8)
ax.set_yticks(range(len(ARMS))); ax.set_yticklabels([n for _, n in ARMS], fontsize=8)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8, color="black" if abs(M[i, j]) < 0.12 else "white")
ax.axhline(4.5, color="black", lw=0.8)
ax.set_title("Change in gold log-probability vs bare option names (dev, Jev 1.13)\nonly |value| >= 0.03 is distinguishable from wording noise", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
out = ROOT / "experiments" / "figures" / "fig10_components.png"
fig.savefig(out, dpi=170)
print("wrote", out)
