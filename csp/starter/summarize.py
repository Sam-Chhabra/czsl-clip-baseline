"""Collect every finished evaluation into one table next to the published numbers.

    python starter/summarize.py

Reads results/clip_*.json (CLIP baseline) and data/model/*/csp_seed*/*.json (CSP, if trained),
prints a markdown table and writes it to results/summary.md.
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

# CSP paper (Nayak et al., ICLR 2023), CLIP ViT-L/14 backbone. S, U, HM, AUC in %.
PAPER = {
    ("closed", "mit-states", "CLIP"): (30.2, 46.0, 26.1, 11.0),
    ("closed", "mit-states", "CSP"): (46.6, 49.9, 36.3, 19.4),
    ("closed", "ut-zappos", "CLIP"): (15.8, 49.1, 15.6, 5.0),
    ("closed", "ut-zappos", "CSP"): (64.2, 66.2, 46.6, 33.0),
    ("closed", "cgqa", "CLIP"): (7.5, 25.0, 8.6, 1.4),
    ("closed", "cgqa", "CSP"): (28.8, 26.8, 20.5, 6.2),
    ("open", "mit-states", "CLIP"): (30.1, 14.3, 12.8, 3.0),
    ("open", "mit-states", "CSP"): (46.3, 15.7, 17.4, 5.7),
    ("open", "ut-zappos", "CLIP"): (15.7, 20.6, 11.2, 2.2),
    ("open", "ut-zappos", "CSP"): (64.1, 44.1, 38.9, 22.7),
    ("open", "cgqa", "CLIP"): (7.5, 4.6, 4.0, 0.27),
    ("open", "cgqa", "CSP"): (28.7, 5.2, 6.9, 1.20),
}


def pct(stats):
    keys = ("best_seen", "best_unseen", "best_hm", "AUC", "attr_acc", "obj_acc")
    return [100 * float(stats[k]) for k in keys]


rows = []
for path in sorted(glob.glob(os.path.join(ROOT, "results", "clip_*.json"))):
    m = re.match(r"clip_(.+)_(mit-states|ut-zappos|cgqa)_(closed|open)\.json", os.path.basename(path))
    if m:
        backbone, dataset, setting = m.groups()
        rows.append((setting, dataset, f"CLIP {backbone}", "CLIP", pct(json.load(open(path))["test"])))

for path in sorted(glob.glob(os.path.join(ROOT, "data", "model", "*", "csp_seed*", "*.json"))):
    dataset = path.split(os.sep)[-3]
    run = path.split(os.sep)[-2]
    name = os.path.basename(path)
    setting = "open" if ".open." in name else "closed"
    epoch = re.search(r"epoch_(\d+)", name)
    label = f"CSP {run}" + (f" ep{epoch.group(1)}" if epoch else "")
    rows.append((setting, dataset, label, "CSP", pct(json.load(open(path))["test"])))

order = {"ut-zappos": 0, "mit-states": 1, "cgqa": 2}
rows.sort(key=lambda r: (r[0], order.get(r[1], 9), r[3], r[2]))

lines = [
    "| setting | dataset | run | S | U | HM | AUC | paper AUC | attr acc | obj acc |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for setting, dataset, label, method, (s, u, hm, auc, att, obj) in rows:
    paper = PAPER.get((setting, dataset, method))
    paper_auc = f"{paper[3]}" if paper and "ViT-B" not in label else "n/a"
    lines.append(
        f"| {setting} | {dataset} | {label} | {s:.1f} | {u:.1f} | {hm:.1f} | {auc:.2f} | {paper_auc} | {att:.1f} | {obj:.1f} |"
    )

table = "\n".join(lines)
if not rows:
    table = "No finished evaluations yet."
print(table)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "summary.md"), "w") as f:
    f.write("# Results (test set, %)\n\nPaper: Nayak et al., ICLR 2023, CLIP ViT-L/14.\n\n" + table + "\n")
