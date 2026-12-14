# Zero-shot CLIP baseline for compositional zero-shot learning

Internal internship (tirocinio interno) at the University of Trento, supervised by
Prof. Massimiliano Mancini.

CLIP ViT-L/14, used zero-shot through the [CSP](https://github.com/BatsResearch/csp) codebase
(Nayak et al., ICLR 2023), on MIT-States, UT-Zappos and C-GQA, in the closed and the open world.
All six settings reproduce the CLIP numbers in Table 2 of the CSP paper to within 0.6 points
(largest difference 0.53).

Report: [report/Chhabra_CZSL_CLIP_baseline_report.pdf](report/Chhabra_CZSL_CLIP_baseline_report.pdf)

## Results

Test split, in %, as ours (paper). Open world at the feasibility thresholds listed by the CSP authors.

| Dataset | World | Seen | Unseen | HM | AUC |
|---|---|---|---|---|---|
| MIT-States | closed | 30.5 (30.2) | 46.1 (46.0) | 26.2 (26.1) | 11.1 (11.0) |
| UT-Zappos | closed | 15.6 (15.8) | 49.1 (49.1) | 15.5 (15.6) | 4.9 (5.0) |
| C-GQA | closed | 7.4 (7.5) | 25.3 (25.0) | 8.7 (8.6) | 1.4 (1.4) |
| MIT-States | open | 30.6 (30.1) | 14.6 (14.3) | 13.1 (12.8) | 3.1 (3.0) |
| UT-Zappos | open | 15.6 (15.7) | 20.8 (20.6) | 11.3 (11.2) | 2.2 (2.2) |
| C-GQA | open | 7.3 (7.5) | 4.5 (4.6) | 4.0 (4.0) | 0.25 (0.27) |

With the threshold the code selects on validation for C-GQA (0.5553 instead of 0.4994), C-GQA open
world drops to 3.1 unseen and 0.19 AUC. Every run, including CLIP ViT-B/32 and attribute/object
accuracy, is in [results/summary.md](results/summary.md); one JSON per run, the run logs and the
environment of each job are in [results/](results/).

## Reproduce

The scripts download the datasets, the CLIP weights and GloVe; nothing large is stored here.

On the DISI cluster, from a laptop with GlobalProtect connected (asks for the UniTN username and
password):

    bash run_on_cluster.sh                     # upload csp/, submit the Slurm jobs, copy results to cluster/
    bash run_on_cluster.sh --watch             # reconnect and keep copying results back
    bash run_on_cluster.sh --threshold-check   # C-GQA open world at the threshold 0.4994

On any machine with an NVIDIA GPU:

    cd csp
    bash starter/01_setup_env.sh     # Python 3.10 env with PyTorch 2.5.1, CLIP weights
    bash starter/run_all.sh          # downloads what is missing, runs everything, writes results/summary.md

C-GQA in the open world is the slow run: 4 h 37 min on an NVIDIA L40S, with 200 GB of RAM
requested. Step-by-step commands: [csp/starter/README.md](csp/starter/README.md).

## Changes to CSP

The first commit is BatsResearch/csp at `7f3e368`, unmodified; the second commit holds every change
made to it. None changes how scores or metrics are computed.

- `evaluate.py`: saves the CLIP baseline's validation and test metrics as JSON, lets the device be
  chosen, tags runs made at a fixed `--threshold`, and no longer fails when a dataset has fewer
  prompts than one text batch.
- `datasets/feasibility.py`: fixes an import error and the data path, and replaces the nested loops
  with a vectorised version, bit-identical on MIT-States and UT-Zappos (`--check`).
- `download_data.sh`: one dataset at a time with retries, and a fallback downloader that still
  verifies the server's certificate.

## Layout

- `csp/`: the CSP code, plus `starter/` (setup, downloads, runs, report) and `starter/disi/` (Slurm)
- `results/`: one JSON per run, `summary.md`, the environment of each job, and `logs/` with every run's log
- `report/`: the report as PDF, and its LaTeX sources in `latex/`
- `run_on_cluster.sh`, `run_on_mac.sh`, `run.sh`: launchers for the cluster and for an Apple-silicon Mac

## Credits

CSP code: Copyright (c) 2022 Brown University, BSD 3-Clause License (`csp/LICENSE`). CLIP: Radford et
al., ICML 2021. Datasets, not redistributed here: MIT-States (Isola et al., CVPR 2015), UT-Zappos50K
(Yu and Grauman, CVPR 2014), C-GQA (Naeem et al., CVPR 2021).
