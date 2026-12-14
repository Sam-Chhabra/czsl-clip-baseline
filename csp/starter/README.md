# CSP starter kit (internship)

Zero-shot CLIP ViT-L/14 on UT-Zappos, MIT-States and C-GQA, closed and open world,
checked against the CSP paper, with the report written from the numbers.
Every run is logged in `logs/RUNLOG.md`; full outputs are in `logs/`.

## On the DISI cluster (normally started by ../run_on_cluster.sh from the Mac)

    bash starter/disi/submit_all.sh      # submits the job chain below
    squeue -u $USER                      # what is queued / running
    bash starter/disi/status.sh          # short progress report

Jobs: `czsl_setup` (Python env, CLIP weights, datasets, GloVe, feasibility; on a GPU node,
as the cluster refuses CPU-only jobs)
→ `czsl_gputest`, `czsl_ut-zappos`, `czsl_mit-states`, `czsl_cgqa-closed`, `czsl_cgqa-open`
(GPU, edu partitions) → `czsl_report`. Partition, time limit and memory are chosen
automatically with `sbatch --test-only` from what your account may use.

## The steps, by hand

    bash starter/00_check_machine.sh          # what the machine has
    bash starter/01_setup_env.sh              # once: Python env + CLIP weights
    bash starter/02_download.sh               # datasets + GloVe
    bash starter/make_feasibility.sh <ds>     # open-world feasibility scores
    bash starter/run_clip.sh <ds> closed      # one run (GPU)
    bash starter/run_all.sh                   # every run (GPU), then table + report
    bash starter/03_report.sh                 # table + report from what has finished

`<ds>` is `ut-zappos`, `mit-states` or `cgqa`. Printed numbers are fractions (0.05 = 5.0 %).

## Outputs

- `results/clip_<model>_<dataset>_<closed|open>.json`: val and test metrics of each run
- `results/summary.md`: all runs next to the paper's numbers
- `results/report.md`: the internship report ([CHECK] marks lines to read)

## Changes to the original CSP code (`git diff`)

- `datasets/feasibility.py`: the README's command crashed (import error) and read/wrote
  `datasets/data/` while `evaluate.py` reads `data/`; the nested Python loops (hours on C-GQA)
  are replaced by an equivalent vectorised version, checked bit-identical with `--check`.
- `evaluate.py`: the CLIP baseline saves its numbers to `results/`; no crash when a dataset
  has fewer pairs than one text batch.
- `download_data.sh`: one dataset at a time, retries, no Perl `rename`, wget or curl.
- Setup: Python 3.10 + PyTorch 2.5.1 instead of Python 3.7 + CUDA 11.3; CLIP weights with a
  Hugging Face fallback; the prompt length adapts if a dataset has long names (identical
  features for any length that fits).

Nothing changes how scores or metrics are computed. `evaluate.py` defaults to ViT-B/32; the
scripts always pass ViT-L/14, the paper's model.

`starter/thesis_later/` trains and evaluates CSP soft prompts: not part of the internship.
