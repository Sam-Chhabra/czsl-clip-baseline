"""Write the internship report from the finished runs.

    python starter/make_report.py

Reads results/clip_*.json, the dataset files and the logs, and writes results/report.md:
task, setup, dataset statistics, results next to the paper, and observations computed
from the numbers. Lines that need a human read are marked [CHECK].
Rerun it any time; it always reflects whatever has finished so far.
"""
import argparse
import datetime
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATASETS = [("ut-zappos", "UT-Zappos"), ("mit-states", "MIT-States"), ("cgqa", "C-GQA")]
NAMES = dict(DATASETS)

# CSP paper (Nayak et al., ICLR 2023), zero-shot CLIP ViT-L/14, test set, %: S, U, HM, AUC
PAPER = {
    ("closed", "mit-states"): (30.2, 46.0, 26.1, 11.0),
    ("closed", "ut-zappos"): (15.8, 49.1, 15.6, 5.0),
    ("closed", "cgqa"): (7.5, 25.0, 8.6, 1.4),
    ("open", "mit-states"): (30.1, 14.3, 12.8, 3.0),
    ("open", "ut-zappos"): (15.7, 20.6, 11.2, 2.2),
    ("open", "cgqa"): (7.5, 4.6, 4.0, 0.27),
}

parser = argparse.ArgumentParser()
parser.add_argument("--backbone", default="ViT-L-14", help="main model tag in the result file names")
parser.add_argument("--small", default="ViT-B-32", help="smaller model tag, if it was run")
parser.add_argument("--author", default="Samrath Singh Chhabra")
args = parser.parse_args()


def load_results():
    res = {}
    for path in glob.glob(os.path.join(ROOT, "results", "clip_*.json")):
        m = re.match(r"clip_(.+)_(mit-states|ut-zappos|cgqa)_(closed|open)\.json", os.path.basename(path))
        if not m:
            continue
        tag, ds, setting = m.groups()
        stats = json.load(open(path))
        test = {k: 100 * float(v) for k, v in stats["test"].items() if isinstance(v, (int, float))}
        test["threshold"] = stats.get("best_threshold")
        res[(tag, ds, setting)] = test
    return res


def dataset_stats(ds):
    """Counts straight from the files, so the table matches what was evaluated."""
    root = os.path.join(ROOT, "data", ds)
    split_dir = os.path.join(root, "compositional-split-natural")
    meta_path = os.path.join(root, "metadata_compositional-split-natural.t7")
    if not (os.path.isdir(split_dir) and os.path.isfile(meta_path)):
        return None

    def pairs(name):
        with open(os.path.join(split_dir, f"{name}_pairs.txt")) as f:
            return {tuple(line.split()) for line in f if len(line.split()) == 2}

    tr, va, te = pairs("train"), pairs("val"), pairs("test")
    attrs = {a for a, _ in tr | va | te}
    objs = {o for _, o in tr | va | te}
    pair_set = tr | va | te
    try:
        import torch
        try:
            meta = torch.load(meta_path, weights_only=False)
        except TypeError:
            meta = torch.load(meta_path)
        # same filter as CompositionDataset: labelled attribute, pair in the split files
        n_img = {s: sum(1 for m in meta if m["set"] == s and m["attr"] != "NA"
                        and (m["attr"], m["obj"]) in pair_set) for s in ("train", "val", "test")}
    except Exception:
        n_img = {"train": None, "val": None, "test": None}
    return {
        "attrs": len(attrs), "objs": len(objs), "open": len(attrs) * len(objs),
        "train_pairs": len(tr), "test_seen": len(te & tr), "test_unseen": len(te - tr),
        "img": n_img,
    }


def fmt(x, d=1):
    return "n/a" if x is None else f"{x:,.{d}f}"


def n(x):
    return "n/a" if x is None else f"{x:,}"


def pretty(tag):  # ViT-L-14 -> ViT-L/14
    return tag[::-1].replace("-", "/", 1)[::-1] if tag.startswith("ViT") else tag


def feasibility_checks():
    """Which datasets passed the fast-vs-original feasibility comparison (from the logs)."""
    passed = []
    for path in glob.glob(os.path.join(ROOT, "logs", "*feasibility_*.log")):
        m = re.search(r"feasibility_(ut-zappos|mit-states|cgqa)\.log$", path)
        if m and "CHECK fast == original: True" in open(path, errors="replace").read():
            passed.append(NAMES[m.group(1)])
    return sorted(set(passed))


def hardware():
    gpus, torch_v, py_v, places = set(), set(), set(), set()
    for path in glob.glob(os.path.join(ROOT, "results", "environment*.txt")):
        env = dict(line.split(": ", 1) for line in open(path).read().splitlines() if ": " in line)
        place = env.get("platform", "DISI cluster (Slurm job)").strip()
        places.add("DISI cluster (Slurm)" if place.startswith("DISI cluster") else place)
        gpu = env.get("gpu", "").strip()
        if gpu:  # "NVIDIA L40S, 46068 MiB" -> "NVIDIA L40S (46068 MiB)"
            gpus.add(f"{gpu.split(', ')[0]} ({gpu.split(', ')[1]})" if ", " in gpu else gpu)
        if env.get("torch"):
            torch_v.add(env["torch"].split(" ")[0])
        if env.get("python"):
            py_v.add(env["python"])
    return sorted(gpus), sorted(torch_v), sorted(py_v), sorted(places)


res = load_results()
B, SB = args.backbone, args.small
L = []
L.append("# Zero-shot CLIP for compositional zero-shot learning: baseline reproduction")
L.append("")
L.append(f"Internship report, {args.author}. Supervisor: Prof. Massimiliano Mancini. "
         f"{datetime.date.today():%d %B %Y}.")
L.append("")

# 1. Task
L.append("## 1. Task")
L.append("")
L.append("In compositional zero-shot learning (CZSL) every image is labelled with an attribute-object "
         "pair, such as *sliced apple* or *leather boots*. The test set contains pairs seen during training "
         "and **unseen** pairs: combinations whose attribute and object each appear in training, but never "
         "together. The difficulty is that an attribute changes appearance with the object it applies to "
         "(Misra et al., 2017), so a model must compose the two concepts rather than recognise them "
         "separately.")
L.append("")
L.append("We evaluate in two settings. In the **closed world** the candidate labels are the pairs that occur "
         "in the dataset splits. In the **open world** (Mancini et al., 2021) every attribute can combine with "
         "every object, so the model must also rank implausible pairs such as *ripe car* below plausible ones; "
         "the candidate set grows from hundreds or thousands of pairs to the full attribute-object product.")
L.append("")
L.append("Vision-language models such as CLIP make a natural starting point: their text encoder can embed any "
         "pair name, including ones never seen together, so unseen compositions cost nothing to represent. "
         "This internship measures how far that goes on its own: CLIP used zero-shot, without any training, "
         "as reported in the CSP paper (Nayak et al., 2023), which later methods build on.")
L.append("")

# 2. Setup
L.append("## 2. Setup")
L.append("")
L.append("**Model.** CLIP (Radford et al., 2021) with the ViT-L/14 image encoder, used zero-shot: no "
         "parameter is trained. Each candidate pair becomes the prompt *\"a photo of [attribute] [object]\"*; "
         "the image and all prompts are encoded, and the pair with the highest cosine similarity is the "
         "prediction. Since CLIP never sees the training split, \"seen\" and \"unseen\" only describe the "
         "dataset split, not the model's experience.")
L.append("")
L.append("**Code.** The official CSP repository (github.com/BatsResearch/csp), adapted to Python 3.10 and "
         "PyTorch 2.5.1 (the original instructions target Python 3.7 and CUDA 11.3, which no longer install). "
         "Changes: the open-world feasibility script crashed and saved its output where the evaluation does not "
         "look for it; its nested loops were replaced by an equivalent vectorised version (hours to minutes on "
         "C-GQA)")
checks = feasibility_checks()
if checks:
    L[-1] += f", verified bit-identical to the original on {' and '.join(checks)}"
L[-1] += ("; the CLIP baseline only printed its results, so saving them was added; the evaluation crashed "
          "when a dataset has fewer pairs than one text batch; the prompt length adapts when a dataset has "
          "names longer than the default 16 tokens (CLIP's causal text encoder gives identical features "
          "either way). No change affects how scores or metrics are computed.")
L.append("")
L.append("**Datasets.** Standard splits (Purushwalkam et al., 2019 for MIT-States and UT-Zappos; "
         "Naeem et al., 2021 for C-GQA, in the updated release distributed with the CSP code). "
         "Counts below are read from the split files used in the runs:")
L.append("")
L.append("| | attributes | objects | train pairs | test seen / unseen pairs | train / val / test images | open-world pairs |")
L.append("|---|---|---|---|---|---|---|")
for ds, name in DATASETS:
    st = dataset_stats(ds)
    if st is None:
        L.append(f"| {name} | not downloaded | | | | | |")
        continue
    im = st["img"]
    L.append(f"| {name} | {st['attrs']} | {st['objs']} | {n(st['train_pairs'])} | "
             f"{n(st['test_seen'])} / {n(st['test_unseen'])} | "
             f"{n(im['train'])} / {n(im['val'])} / {n(im['test'])} | {n(st['open'])} |")
L.append("")
L.append("**Metrics.** Following the generalised CZSL protocol (Purushwalkam et al., 2019), a calibration "
         "bias is added to the scores of unseen pairs and swept from strongly negative to strongly positive. "
         "This traces a curve of seen against unseen accuracy, from which we report the best seen accuracy "
         "(S), the best unseen accuracy (U), the best harmonic mean of the two (HM) and the area under the "
         "curve (AUC), the headline metric. In the open world, pairs whose feasibility score (GloVe "
         "similarity to training pairs, Mancini et al., 2021) falls below a threshold are removed from the "
         "candidates; the threshold is chosen on the validation set.")
L.append("")
gpus, torch_v, py_v, places = hardware()
if gpus or torch_v:
    L.append(f"**Hardware.** {' and '.join(places)}, {' and '.join(gpus) if gpus else 'GPU not recorded'}; "
             f"PyTorch {', '.join(torch_v) or 'n/a'}, Python {', '.join(py_v) or 'n/a'}. CLIP runs in half "
             "precision on the GPU, as in the original code.")
    L.append("")

# 3. Results
L.append("## 3. Results")
L.append("")
L.append("Test set, %. *Paper* is the zero-shot CLIP ViT-L/14 row reported by Nayak et al. (2023).")
L.append("")
L.append("| setting | dataset | S | U | HM | AUC | paper AUC | difference |")
L.append("|---|---|---|---|---|---|---|---|")
rows = []
for setting in ("closed", "open"):
    for ds, name in DATASETS:
        r = res.get((B, ds, setting))
        p = PAPER[(setting, ds)]
        if r is None:
            L.append(f"| {setting} | {name} | not run | | | | {p[3]} | |")
            continue
        diff = r["AUC"] - p[3]
        rows.append((setting, ds, r, p, diff))
        L.append(f"| {setting} | {name} | {fmt(r['best_seen'])} | {fmt(r['best_unseen'])} | "
                 f"{fmt(r['best_hm'])} | **{fmt(r['AUC'], 2)}** | {p[3]} | {diff:+.2f} |")
L.append("")
L.append("Paper values for S / U / HM, for reference: " + "; ".join(
    f"{NAMES[ds]} {s} {PAPER[(s, ds)][0]} / {PAPER[(s, ds)][1]} / {PAPER[(s, ds)][2]}"
    for s in ("closed", "open") for ds, _ in DATASETS) + ".")
L.append("")

closed_rows = [(ds, res[(B, ds, "closed")]) for ds, _ in DATASETS if (B, ds, "closed") in res]
if closed_rows:
    L.append("Attribute and object accuracy of the top prediction (closed world, no calibration bias):")
    L.append("")
    L.append("| dataset | attribute accuracy | object accuracy |")
    L.append("|---|---|---|")
    for ds, r in closed_rows:
        L.append(f"| {NAMES[ds]} | {fmt(r.get('attr_acc'))} | {fmt(r.get('obj_acc'))} |")
    L.append("")

small_rows = [(ds, res[(SB, ds, "closed")], res.get((B, ds, "closed"))) for ds, _ in DATASETS if (SB, ds, "closed") in res]
if small_rows:
    L.append("Smaller backbone, closed world AUC:")
    L.append("")
    L.append(f"| dataset | {pretty(SB)} | {pretty(B)} |")
    L.append("|---|---|---|")
    for ds, rs, rb in small_rows:
        L.append(f"| {NAMES[ds]} | {fmt(rs['AUC'], 2)} | {fmt(rb['AUC'], 2) if rb else 'n/a'} |")
    L.append("")

# 4. Observations
L.append("## 4. Observations")
L.append("")
L.append("*[CHECK] Generated from the numbers above. Read them, keep what holds, and add your own.*")
L.append("")
obs = []
if rows:
    def close(diff, paper_auc):
        return abs(diff) <= max(0.5, 0.1 * paper_auc)
    ok = [x for x in rows if close(x[4], x[3][3])]
    off = [x for x in rows if not close(x[4], x[3][3])]
    text = (f"**Reproduction.** {len(ok)} of {len(rows)} runs match the published AUC "
            f"(within 0.5 points, or 10% of the value)")
    if off:
        text += "; these differ: " + ", ".join(
            f"{NAMES[ds]} {s} ({fmt(r['AUC'], 2)} vs {p[3]})" for s, ds, r, p, _ in off)
        text += ". [CHECK] Possible causes: library versions, image preprocessing, or the open-world threshold."
    else:
        text += ". The setup reproduces the paper."
    obs.append(text)

gaps = [(ds, r["obj_acc"] - r["attr_acc"], r) for ds, r in closed_rows if "attr_acc" in r and "obj_acc" in r]
if gaps:
    detail = "; ".join(f"{NAMES[ds]}: object {fmt(r['obj_acc'])}%, attribute {fmt(r['attr_acc'])}%"
                       for ds, _, r in gaps)
    if all(g > 0 for _, g, _ in gaps):
        obs.append("**Attributes are the weak point.** CLIP identifies the object more often than the "
                   f"attribute ({detail}). A likely reason is that web captions name objects consistently but "
                   "describe states and materials less often. This is where adaptation methods such as soft "
                   "prompting have the most room to help.")
    else:
        obs.append(f"**Attribute vs object accuracy.** {detail}. [CHECK] Comment on the pattern.")

drops, s_loss, u_loss = [], [], []
for ds, name in DATASETS:
    c, o = res.get((B, ds, "closed")), res.get((B, ds, "open"))
    if c and o and c["AUC"] > 0:
        s_loss.append(c["best_seen"] - o["best_seen"])
        u_loss.append(c["best_unseen"] - o["best_unseen"])
        st = dataset_stats(ds)
        size = f", with {n(st['open'])} candidate pairs" if st else ""
        drops.append(f"{name} {fmt(c['AUC'], 2)} to {fmt(o['AUC'], 2)} "
                     f"({100 * (o['AUC'] - c['AUC']) / c['AUC']:+.0f}%{size})")
if drops:
    harder = all(res[(B, ds, "open")]["AUC"] < res[(B, ds, "closed")]["AUC"]
                 for ds, _ in DATASETS if (B, ds, "open") in res and (B, ds, "closed") in res)
    head = "**The open world is much harder.** AUC falls" if harder else "**Closed vs open world.** AUC goes"
    text = f"{head} from closed to open world: " + "; ".join(drops) + "."
    if harder and sum(u_loss) > sum(s_loss):
        text += (f" The loss is mostly on unseen pairs (best unseen accuracy drops by "
                 f"{sum(u_loss) / len(u_loss):.1f} points on average, best seen by {sum(s_loss) / len(s_loss):.1f}): "
                 "they now compete with every implausible combination, and the feasibility filter only "
                 "removes part of them.")
    obs.append(text)

if small_rows:
    parts = [f"{NAMES[ds]} {fmt(rs['AUC'], 2)} vs {fmt(rb['AUC'], 2)}" for ds, rs, rb in small_rows if rb]
    if parts:
        obs.append(f"**Model size.** {pretty(SB)} against {pretty(B)} (closed AUC): " + "; ".join(parts) + ".")

missing = [f"{NAMES[ds]} {s}" for s in ("closed", "open") for ds, _ in DATASETS if (B, ds, s) not in res]
if missing:
    obs.append("**Not run yet:** " + ", ".join(missing) + ". [CHECK] If C-GQA open world ran out of "
               "memory or time, say so: it scores every image against 278k pairs, and the CSP authors report "
               "needing 256 GB of RAM for it.")
for o in obs:
    L.append(f"- {o}")
L.append("")

# 5. Next steps
L.append("## 5. Next steps")
L.append("")
L.append("*[CHECK] A proposal to discuss, edit freely.*")
L.append("")
L.append("1. Train CSP soft prompts on the same pipeline, as the trained reference point (the code is in place).")
L.append("2. Choose the thesis scenario. The results point to the open world, where zero-shot CLIP loses most "
         "of its accuracy and the bottleneck is deciding which pairs are feasible. Known techniques to start "
         "from: feasibility from word embeddings (CompCos, Mancini et al., 2021), from external knowledge "
         "(KG-SP, Karthik et al., 2022) and from large language models (FLM, Kim et al., 2025). A thesis "
         "could compare these feasibility sources on top of CLIP and CSP under one evaluation protocol.")
L.append("")

# References
L.append("## References")
L.append("")
for ref in [
    "Misra, Gupta, Hebert. From Red Wine to Red Tomato: Composition with Context. CVPR 2017.",
    "Purushwalkam, Nickel, Gupta, Ranzato. Task-Driven Modular Networks for Zero-Shot Compositional Learning. ICCV 2019.",
    "Mancini, Naeem, Xian, Akata. Open World Compositional Zero-Shot Learning. CVPR 2021.",
    "Naeem, Xian, Tombari, Akata. Learning Graph Embeddings for Compositional Zero-Shot Learning. CVPR 2021.",
    "Karthik, Mancini, Akata. KG-SP: Knowledge Guided Simple Primitives for Open World Compositional Zero-Shot Learning. CVPR 2022.",
    "Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.",
    "Nayak, Yu, Bach. Learning to Compose Soft Prompts for Compositional Zero-Shot Learning. ICLR 2023. Code: github.com/BatsResearch/csp",
    "Kim, Alaniz, Schmid, Akata. Feasibility with Language Models for Open-World Compositional Zero-Shot Learning. arXiv:2505.11181, 2025.",
    "Isola, Lim, Adelson. Discovering States and Transformations in Image Collections. CVPR 2015 (MIT-States).",
    "Yu, Grauman. Fine-Grained Visual Comparisons with Local Learning. CVPR 2014 (UT-Zappos).",
    "Pennington, Socher, Manning. GloVe: Global Vectors for Word Representation. EMNLP 2014.",
    "Mancini. Compositional Zero-Shot Learning, in the ICCV 2023 tutorial \"Visual Recognition Beyond the Comfort Zone\".",
]:
    L.append(f"- {ref}")
L.append("")

out = os.path.join(ROOT, "results", "report.md")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    f.write("\n".join(L))
done = sum(1 for k in res if k[0] == B)
print(f"Report written to {out} ({done} of 6 main runs finished)")
