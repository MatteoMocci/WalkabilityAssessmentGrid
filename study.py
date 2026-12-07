#!/usr/bin/env python3
"""One entry point for the experiments of this repository, on Linux, Windows and macOS.

    python study.py status                      # completed folds of the backbone x view grid
    python study.py first-experiment            # Swin street: ordinal head, then the soft-label CE baseline
    python study.py finetune                    # full / frozen / lpft, then a learning-rate grid on the best mode
    python study.py grid                        # 6 backbones x street / aerial / avg / late fusion / dual encoder
    python study.py grid --backbones swin_base vgg16
    python study.py classify                    # Swin, binned mean rating (3 and 4 levels) x 4 modalities, plain CE
    python study.py tune                        # hyperparameter search for 3-class Swin street, selected on macro-F1
    python study.py cls-grid                    # 3-class classifier, 6 backbones x 4 modalities, t15 recipe, boosts
    python study.py crowd                       # Swin, 5-class soft-label CE vs CrowdLayer (VW+B), 4 modalities
    python study.py glmm                        # beta GLMM of the 3-class grid on macro-F1 (--metrics f1 accuracy ...)
    python study.py report                     # one comparison per experiment in results/report/ (no training)

Single command on a fresh clone: if the environment (.venv) does not exist yet, it is created
first with setup_env.py; when started with another Python, the command reruns itself inside
.venv. Set STUDY_NO_VENV=1 to use the current interpreter as it is.

Every study resumes where it stopped: finished folds are skipped (see run_status.py).
Arguments this script does not know are passed to run_ordinal.py, e.g.
    python study.py grid --device cpu --folds 0 --epochs 1      # quick check on a machine without GPU
"""

import argparse
import datetime
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
BACKBONES = ["swin_base", "vit_base", "deit_base", "vgg16", "googlenet", "alexnet"]
GRID_VIEWS = ["street", "aerial", "avg", "late", "dual"]
VENV = os.environ.get("STUDY_VENV", os.path.join(HERE, ".venv"))


def ensure_environment():
    """Run inside the project's environment: create it with setup_env.py if missing, then rerun this command in it."""
    if os.environ.get("STUDY_NO_VENV") == "1" or os.path.realpath(sys.prefix) == os.path.realpath(VENV):
        return
    py = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
    if not os.path.exists(py):
        print(f"No environment in {VENV}: creating it with setup_env.py (first run only, takes a few minutes)",
              flush=True)
        if subprocess.run([sys.executable, os.path.join(HERE, "setup_env.py"), "--venv", VENV]).returncode != 0:
            raise SystemExit("Environment setup failed (see above).")
    raise SystemExit(subprocess.run([py, os.path.abspath(__file__), *sys.argv[1:]]).returncode)


class Study:
    """Shared logging and process handling: one timestamped log per study launch."""

    def __init__(self, out_dir, name):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.log_path = os.path.join(out_dir, f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log")

    def log(self, msg):
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def tool(self, *args, echo=True):
        """Run a helper script; its output goes to the console (if echo) and the study log. Returns stdout."""
        res = subprocess.run([PY, *args], cwd=HERE, capture_output=True, text=True)
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            self.log(f"FAILED: {' '.join(args)}")
            raise SystemExit(1)
        if echo:
            print(res.stdout, end="", flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(res.stdout)
        return res.stdout

    def train(self, label, args):
        """One run_ordinal.py run (progress bars on the console, details in the run's train.log)."""
        self.log(f"[{label}] start")
        t0 = time.time()
        code = subprocess.run([PY, "run_ordinal.py", *args], cwd=HERE).returncode
        minutes = int((time.time() - t0) // 60)
        if code != 0:
            self.log(f"[{label}] FAILED after {minutes} min, see the run's train.log")
            raise SystemExit(1)
        self.log(f"[{label}] done in {minutes} min")


def first_experiment(opts, extra):
    """Swin (or --model) on street images: ordinal head, then the soft-label CE baseline, 10 folds each."""
    s = Study(opts.out_dir, f"experiment_{opts.model}")
    s.log(f"experiment start: model={opts.model} extra args: {' '.join(extra)}")
    for head in ("ordinal", "ce"):
        s.train(head, ["--head", head, "--model", opts.model, "--out-dir", opts.out_dir, *extra])
    s.log("experiment finished")


def finetune(opts, extra):
    """
    1) full / frozen / lpft at their default learning rates
    2) best mode = lowest mean validation loss (test folds never used)
    3) learning-rate grid on that mode
    4) per fold, the learning rate with the lowest validation loss (nested), then comparison tables
    """
    out, m = opts.out_dir, opts.model
    d = os.path.join(out, f"street_{m}_ordinal")
    s = Study(out, "study")
    s.log(f"fine-tuning study start: model={m} extra args: {' '.join(extra)}")
    base = ["--head", "ordinal", "--model", m, "--out-dir", out]
    s.train("full lr=5e-5", [*base, "--finetune", "full", "--lr", "5e-5", "--tag", "lr5e-5", *extra])
    s.train("frozen head_lr=1e-3", [*base, "--finetune", "frozen", "--head-lr", "1e-3", "--tag", "lr1e-3", *extra])
    s.train("lpft head_lr=1e-3 lr=5e-5",
            [*base, "--finetune", "lpft", "--head-lr", "1e-3", "--lr", "5e-5", "--tag", "lr5e-5", *extra])

    s.log("choosing the best mode on validation loss")
    best = s.tool("select_finetune.py", "choose", f"full={d}_lr5e-5", f"frozen={d}_frozen_lr1e-3",
                  f"lpft={d}_lpft_lr5e-5").strip().splitlines()[-1]
    s.log(f"best mode: {best}")
    prefix, flags, lr_flag, default, grid = {
        "full": (d, ["--finetune", "full"], "--lr", "5e-5", ["1e-5", "2e-5", "1e-4"]),
        "frozen": (f"{d}_frozen", ["--finetune", "frozen"], "--head-lr", "1e-3", ["3e-4", "3e-3", "1e-2"]),
        "lpft": (f"{d}_lpft", ["--finetune", "lpft", "--head-lr", "1e-3"], "--lr", "5e-5", ["1e-5", "2e-5", "1e-4"]),
    }[best]
    runs = [f"{prefix}_lr{default}"]
    for lr in grid:
        s.train(f"{best} {lr_flag}={lr}", [*base, *flags, lr_flag, lr, "--tag", f"lr{lr}", *extra])
        runs.append(f"{prefix}_lr{lr}")

    s.log("selecting the learning rate per fold on validation loss")
    selected = f"{prefix}_lrselected"
    s.tool("select_finetune.py", "nested", "--out", selected, *runs)
    s.tool("evaluate_runs.py", *runs, "--out-dir", os.path.join(out, "grid"), echo=False)
    s.tool("evaluate_runs.py", f"{d}_lr5e-5", f"{d}_frozen_lr1e-3", f"{d}_lpft_lr5e-5", selected, "--out-dir", out)
    s.log(f"fine-tuning study finished: {out}/comparison.md, {out}/grid/comparison.md, {selected}/lr_choice.csv")


def grid(opts, extra):
    """
    Backbones x views, ordinal head, full fine-tuning, views in order across all backbones:
    street and aerial (weights saved), avg (no training), late fusion, dual encoder; then comparisons.
    """
    out, bbs = opts.out_dir, opts.backbones
    run = lambda view, b: os.path.join(out, f"{view}_{b}_ordinal")
    s = Study(out, "grid")
    s.log(f"backbone grid start: backbones={' '.join(bbs)} extra args: {' '.join(extra)}")
    s.tool("run_status.py", out)
    base = ["--head", "ordinal", "--out-dir", out]
    for view in ("street", "aerial"):
        for b in bbs:
            s.train(f"{view} {b}", [*base, "--view", view, "--model", b, "--save-weights", *extra])
            s.tool("run_status.py", out, echo=False)
    for b in bbs:
        s.tool("fuse_predictions.py", "--street", run("street", b), "--aerial", run("aerial", b),
               "--out", run("avg", b))
    s.tool("run_status.py", out, echo=False)
    for view in ("late", "dual"):
        for b in bbs:
            s.train(f"{view} {b}", [*base, "--view", view, "--model", b, *extra])
            s.tool("run_status.py", out, echo=False)

    s.log("writing comparisons")
    for view in GRID_VIEWS:
        s.tool("evaluate_runs.py", *[run(view, b) for b in bbs], "--out-dir", os.path.join(out, "by_view", view),
               echo=False)
    for b in bbs:
        s.tool("evaluate_runs.py", *[run(v, b) for v in GRID_VIEWS], "--out-dir", os.path.join(out, "by_backbone", b),
               echo=False)
    s.tool("grid_overview.py", out)
    s.log(f"backbone grid finished: {out}/overview.txt, {out}/by_view/*/comparison.md, {out}/by_backbone/*/comparison.md")


R, FT, CO, GR = "results", os.path.join("results", "finetune"), os.path.join("results", "coral"), \
    os.path.join("results", "grid")
# (folder, title, question, run folders; the first run is the reference of the paired tests)
EXPERIMENTS = [
    ("01_ordinal_vs_ce", "Ordinal head vs soft-label CE baseline (Swin-B, street)",
     "Does the cumulative ordinal head beat a 5-class CE head trained on the same two ratings?",
     [f"{R}/street_swin_base_ordinal", f"{R}/street_swin_base_ce"]),
    ("03_selection_on_qwk", "Epoch selection on validation QWK instead of validation loss",
     "Does choosing the epoch by validation QWK (as in Damandeh & Saberi) improve the test results?",
     [f"{R}/street_swin_base_ordinal", f"{R}/street_swin_base_ordinal_qwk", f"{R}/street_swin_base_ce",
      f"{R}/street_swin_base_ce_qwk"]),
    ("04_lr_schedule", "Warmup + cosine decay + layer-wise learning rates (Damandeh & Saberi recipe)",
     "Does the article's training schedule reduce the early overfitting and improve the results?",
     [f"{R}/street_swin_base_ordinal", f"{R}/street_swin_base_ordinal_sched", f"{R}/street_swin_base_ce",
      f"{R}/street_swin_base_ce_sched"]),
    ("05_finetuning_modes", "Full fine-tuning vs frozen backbone vs head-then-last-stage (lpft)",
     "Does training less of the backbone limit overfitting? (lpft_lrselected: learning rate chosen per fold on "
     "validation loss)",
     [f"{FT}/street_swin_base_ordinal_lr5e-5", f"{FT}/street_swin_base_ordinal_frozen_lr1e-3",
      f"{FT}/street_swin_base_ordinal_lpft_lr5e-5", f"{FT}/street_swin_base_ordinal_lpft_lrselected"]),
    ("05b_lpft_learning_rates", "Learning rates of the lpft last-stage phase",
     "How sensitive is the best fine-tuning mode to its learning rate?",
     [f"{FT}/street_swin_base_ordinal_lpft_lr5e-5", f"{FT}/street_swin_base_ordinal_lpft_lr1e-5",
      f"{FT}/street_swin_base_ordinal_lpft_lr2e-5", f"{FT}/street_swin_base_ordinal_lpft_lr1e-4"]),
    ("06_coral", "CORAL output layer (shared weights) vs independent thresholds",
     "Does a rank-consistent CORAL head help? (prior: biases start at the training rates; fixed: reference "
     "initialisation)",
     [f"{FT}/street_swin_base_ordinal_lr5e-5", f"{CO}/street_swin_base_ordinal_coral_prior",
      f"{CO}/street_swin_base_ordinal_coral"]),
]
KEY_METRICS = [("qwk", "QWK"), ("tuned_qwk", "QWK tuned"), ("mean_absolute_error", "MAE"),
               ("one_off_accuracy", "within-1"), ("score_spearman", "Spearman")]


def _summary(run):
    """{metric: mean over folds} at full precision, from a run's metrics_by_fold.csv."""
    import csv
    import math
    path = os.path.join(run, "metrics_by_fold.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k, _ in KEY_METRICS:
        vals = [float(r[k]) for r in rows if r.get(k) not in (None, "", "nan")]
        if vals and not any(math.isnan(v) for v in vals):
            out[k] = sum(vals) / len(vals)
    return out


def _key_table(runs):
    """Fixed-width table of the key metrics (mean over folds) for the given run folders."""
    names = [os.path.basename(os.path.normpath(r)) for r in runs]
    width = max(len(n) for n in names) + 2
    lines = [f"{'run':{width}s}" + "".join(f"{label:>11s}" for _, label in KEY_METRICS)]
    for run, name in zip(runs, names):
        summ = _summary(run)
        lines.append(f"{name:{width}s}" + "".join(
            f"{summ[k]:>11.3f}" if k in summ else f"{'-':>11s}" for k, _ in KEY_METRICS))
    return "\n".join(lines)


def report(opts, extra):
    """
    Regenerate every comparison from the saved predictions (no training) into one folder,
    with the same metric set everywhere, plus an index (README.md) of the experiments.
    """
    import shutil
    out = opts.out_dir
    s = Study(out, "report")
    s.log(f"writing the report to {out}")
    index = ["# Results of the ordinal walkability study", "",
             "Every table below is regenerated from the saved test and validation predictions by "
             "`python study.py report`. Mean over the 10 spatial folds; full tables (mean ± SD, paired "
             "Wilcoxon tests against the first run, human reference) are in each experiment's `comparison.md`.",
             "",
             "- QWK: 0.5 rule = class 1 + #{P(Y>k) > 0.5}; tuned = the four thresholds tuned for QWK on the "
             "validation fold (runs 01–04 have no saved validation predictions: their thresholds are "
             "cross-fitted on the other folds' test predictions).",
             "- MAE and within-1: of the predicted class against each of the two raters; Spearman: of the "
             "continuous score 1 + Σ P(Y>k) against the mean rating.",
             "- Human reference (one rater scored against the other): QWK 0.342, MAE 1.030, within-1 0.742.",
             "- The p-values are approximate: the 10 folds share most of their training data.", ""]
    for folder, title, question, runs in EXPERIMENTS:
        present = [r for r in runs if os.path.isdir(r)]
        if len(present) < 2:
            s.log(f"skipping {folder}: run folders missing")
            continue
        s.tool("evaluate_runs.py", *present, "--out-dir", os.path.join(out, folder), echo=False)
        index += [f"## {folder}: {title}", "", question, "", "```", _key_table(present), "```", "",
                  f"Details: [`{folder}/comparison.md`]({folder}/comparison.md)", ""]
        if folder == "01_ordinal_vs_ce":
            index += _decoding_section(s, out, present)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(index))
    _grid_section(s, out, index)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(index))
    s.log(f"report written: {out}/README.md")


def _decoding_section(s, out, decoding_runs):
    """02: decoding rules on the experiment-01 runs; returns the index lines."""
    index = []
    if decoding_runs:
        os.makedirs(os.path.join(out, "02_decoding_rules"), exist_ok=True)
        s.tool("compare_decoders.py", *decoding_runs, "--out",
               os.path.join(out, "02_decoding_rules", "decoding_comparison.txt"), echo=False)
        index += ["## 02_decoding_rules: from cumulative probabilities to a class", "",
                  "0.5 rule vs rounding the expected score vs thresholds tuned for QWK (cross-fitted), with "
                  "per-class recall and confusion matrices.", "",
                  "Details: [`02_decoding_rules/decoding_comparison.txt`](02_decoding_rules/decoding_comparison.txt)", ""]
    return index


def _grid_section(s, out, index):
    """07: backbone x view grid comparisons and overview; appends to the index."""
    import shutil
    if os.path.isdir(GR):
        grid_out = os.path.join(out, "07_backbone_view_grid")
        for view in GRID_VIEWS:
            runs = [os.path.join(GR, f"{view}_{b}_ordinal") for b in BACKBONES]
            s.tool("evaluate_runs.py", *[r for r in runs if os.path.isdir(r)], "--out-dir",
                   os.path.join(grid_out, "by_view", view), echo=False)
        for b in BACKBONES:
            runs = [os.path.join(GR, f"{v}_{b}_ordinal") for v in GRID_VIEWS]
            s.tool("evaluate_runs.py", *[r for r in runs if os.path.isdir(r)], "--out-dir",
                   os.path.join(grid_out, "by_backbone", b), echo=False)
        s.tool("grid_overview.py", GR, echo=False)
        shutil.copy(os.path.join(GR, "overview.txt"), os.path.join(grid_out, "overview.txt"))
        for name in ("tables.md", "tables.csv"):
            shutil.copy(os.path.join(GR, name), os.path.join(grid_out, name))
        with open(os.path.join(grid_out, "overview.txt"), encoding="utf-8") as f:
            blocks = f.read().split("\n\n")
        keep = [b for b in blocks if b.startswith(("QWK, 0.5 rule", "QWK, tuned thresholds",
                                                    "Spearman, continuous score"))]
        index += ["## 07_backbone_view_grid: 6 backbones × 5 views (ordinal head, full fine-tuning)", "",
                  "Views: street (4 Street View tiles), aerial (orthophoto), avg (average of the street-only and "
                  "aerial-only probabilities), late (fusion head on the fixed trained encoders), dual (both "
                  "encoders trained jointly).", "", "```", "\n\n".join(keep), "```", "",
                  "Details: [`overview.txt`](07_backbone_view_grid/overview.txt) (also MAE, within-1, BCE), "
                  "`by_view/<view>/comparison.md`, `by_backbone/<backbone>/comparison.md`", ""]


def classify(opts, extra):
    """
    Image classification of the binned mean rating (3 and 4 levels) with one backbone and the four
    modalities: street and aerial (weights saved), then late fusion and dual encoder; then tables.
    """
    out, m = opts.out_dir, opts.model
    s = Study(out, "classify")
    s.log(f"classification study start: model={m} levels={' '.join(map(str, opts.levels))} "
          f"extra args: {' '.join(extra)}")
    for levels in opts.levels:
        base = ["--head", "cls", "--levels", str(levels), "--model", m, "--out-dir", out]
        for view in ("street", "aerial"):
            s.train(f"{levels} levels {view}", [*base, "--view", view, "--save-weights", *extra])
        for view in ("late", "dual"):
            s.train(f"{levels} levels {view}", [*base, "--view", view, *extra])
    s.tool("cls_tables.py", out, "--model", m)
    s.log(f"classification study finished: {out}/tables.md")


TUNE_FOLDS = [0, 3, 6]          # configurations are ranked on these folds' test predictions only
REPORT_FOLDS = [1, 2, 4, 5, 7, 8, 9]   # the final comparison uses only folds never seen by the selection
TUNE_SPACE = {"lr": ["1e-5", "2e-5", "5e-5", "1e-4"], "weight_decay": ["0.01", "0.05", "0.1"],
              "label_smoothing": ["0", "0.1", "0.2"], "finetune": ["full", "lpft"], "schedule": ["constant", "cosine"],
              "aug_copies": ["1", "2"], "class_weights": ["none", "balanced"], "monitor": ["loss", "f1"]}
TUNE_BASELINE = {"lr": "5e-5", "weight_decay": "0.01", "label_smoothing": "0", "finetune": "full",
                 "schedule": "constant", "aug_copies": "1", "class_weights": "none", "monitor": "loss"}


def _tune_configs(n, seed=2026):
    """n distinct random configurations (lpft only with the constant schedule), excluding the baseline."""
    import random
    rng, configs = random.Random(seed), []
    while len(configs) < n:
        c = {k: rng.choice(v) for k, v in TUNE_SPACE.items()}
        if c["finetune"] == "lpft":
            c["schedule"] = "constant"
        if c != TUNE_BASELINE and c not in configs:
            configs.append(c)
    return configs


def _cls_fold_scores(run, folds):
    """{fold: test metrics} of a classification run, recomputed from its saved predictions."""
    import csv
    import numpy as np
    from metrics_utils import classification_metrics
    out = {}
    for k in folds:
        path = os.path.join(run, f"fold_{k}_preds.csv")
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        k_cls = sum(1 for c in rows[0] if c.startswith("prob_"))
        out[k] = classification_metrics(np.array([int(r["pred_class"]) for r in rows]),
                                        np.array([int(r["label"]) for r in rows]), k_cls)
    return out


def _tune_run(parent, m, c, name):
    """Run folder of a tuning run: run_ordinal adds _lpft / _frozen for those fine-tuning modes."""
    mode = "" if c["finetune"] == "full" else f"_{c['finetune']}"
    return os.path.join(parent, f"street_{m}_cls3{mode}_{name}")


def _flags(c):
    return ["--lr", c["lr"], "--weight-decay", c["weight_decay"], "--label-smoothing", c["label_smoothing"],
            "--finetune", c["finetune"], "--schedule", c["schedule"], "--aug-copies", c["aug_copies"],
            "--class-weights", c["class_weights"], "--monitor", c["monitor"]]


def tune(opts, extra):
    """
    Hyperparameter search for 3-class image classification (Swin-B, street), selected on macro-F1:
    1) the baseline and opts.configs random configurations are trained on the tuning folds 0, 3, 6 and
       ranked by mean test macro-F1 on those folds only;
    2) the opts.top best are trained on the 7 remaining folds and compared with the baseline there,
       fold by fold (paired Wilcoxon), so the reported gains come from folds the selection never saw.
    The baseline is the existing run of python study.py classify (results/classification).
    """
    import json
    import numpy as np
    from scipy.stats import wilcoxon
    out, m = opts.out_dir, opts.model
    baseline = os.path.join(opts.baseline_dir, f"street_{m}_cls3")
    s = Study(out, "tune")
    configs = _tune_configs(opts.configs)
    with open(os.path.join(out, "configs.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline": TUNE_BASELINE, **{f"t{i:02d}": c for i, c in enumerate(configs, 1)}}, f, indent=2)
    s.log(f"tuning start: {len(configs)} configurations + baseline, tuning folds {TUNE_FOLDS}, "
          f"report folds {REPORT_FOLDS}, extra args: {' '.join(extra)}")
    base = ["--head", "cls", "--levels", "3", "--view", "street", "--model", m]
    if not os.path.isdir(baseline) and not opts.report_only:
        s.train("baseline (all folds)", [*base, "--out-dir", opts.baseline_dir, *extra])

    search = os.path.join(out, "search")
    for i, c in enumerate(configs, 1):
        if opts.report_only:
            continue
        s.train(f"t{i:02d} search", [*base, "--out-dir", search, "--folds", ",".join(map(str, TUNE_FOLDS)),
                                     "--tag", f"t{i:02d}", *_flags(c), *extra])
    ranking = [("baseline", TUNE_BASELINE, baseline)] + \
              [(f"t{i:02d}", c, _tune_run(search, m, c, f"t{i:02d}")) for i, c in enumerate(configs, 1)]
    rows = []
    for name, c, run in ranking:
        sc = _cls_fold_scores(run, TUNE_FOLDS)
        rows.append((float(np.mean([v["f1"] for v in sc.values()])) if sc else float("nan"),
                     float(np.mean([v["accuracy"] for v in sc.values()])) if sc else float("nan"), name, c))
    rows.sort(key=lambda r: -r[0] if r[0] == r[0] else 1)
    lines = ["# Hyperparameter search: 3-class Swin-B street, ranked by macro-F1 on tuning folds 0, 3, 6", "",
             "| Rank | Config | Macro-F1 | Accuracy | " + " | ".join(TUNE_SPACE) + " |",
             "|---|---|---|---|" + "---|" * len(TUNE_SPACE)]
    for r, (f1, acc, name, c) in enumerate(rows, 1):
        lines.append(f"| {r} | {name} | {f1:.3f} | {acc:.3f} | " + " | ".join(c[k] for k in TUNE_SPACE) + " |")
    with open(os.path.join(out, "ranking.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    s.log("ranking written: " + os.path.join(out, "ranking.md"))
    print("\n".join(lines[:8 + opts.top]))

    final_dir = os.path.join(out, "final")
    if opts.report_only:  # the configurations already trained on the report folds
        finals = [(name, c) for _, _, name, c in rows
                  if name != "baseline" and os.path.isdir(_tune_run(final_dir, m, c, name))]
    else:
        finals = [(name, c) for _, _, name, c in rows if name != "baseline"][:opts.top]
    compared = [("baseline", baseline)]
    for name, c in finals:
        if not opts.report_only:
            s.train(f"{name} final", [*base, "--out-dir", final_dir, "--folds", ",".join(map(str, REPORT_FOLDS)),
                                      "--tag", name, *_flags(c), *extra])
        compared.append((name, _tune_run(final_dir, m, c, name)))

    keys = [("accuracy", "Accuracy"), ("f1", "Macro-F1"), ("qwk", "QWK"), ("amae", "MAE^M"),
            ("recall_1", "Recall 1"), ("recall_2", "Recall 2"), ("recall_3", "Recall 3")]
    scores = {name: _cls_fold_scores(run, REPORT_FOLDS) for name, run in compared}
    lines = ["# Tuned vs baseline on the 7 report folds (1, 2, 4, 5, 7, 8, 9), never used for selection", "",
             "Mean ± SD over folds; Δ and p = paired Wilcoxon against the baseline, fold by fold.", "",
             "| Config | " + " | ".join(l for _, l in keys) + " |", "|---|" + "---|" * len(keys)]
    for name, _ in compared:
        cells = []
        for k, _ in keys:
            v = np.array([scores[name][f][k] for f in REPORT_FOLDS if f in scores[name]])
            cell = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else "-"
            if name != "baseline" and len(v) == len(REPORT_FOLDS):
                b = np.array([scores["baseline"][f][k] for f in REPORT_FOLDS])
                d = v - b
                cell += f" (Δ {d.mean():+.3f}, p={wilcoxon(d).pvalue:.3f})" if np.any(d != 0) else " (Δ 0)"
            cells.append(cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Configurations:"] + [f"- {name}: " + ", ".join(f"{k}={v}" for k, v in c.items())
                                         for name, c in [("baseline", TUNE_BASELINE)] + finals]
    with open(os.path.join(out, "comparison.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    s.log(f"tuning finished: {out}/ranking.md, {out}/comparison.md")


def cls_grid(opts, extra):
    """
    3-class image classification (softmax head) for every backbone and modality with the t15 recipe:
    transformers lr 2e-5, weight decay 0.05, 2 augmented copies; CNNs their SGD recipe with 2 copies.
    Street and aerial save their weights for late fusion. Ends with per-modality tables, plain and
    with class boosts tuned on validation.
    """
    out, bbs = opts.out_dir, opts.backbones
    s = Study(out, "cls_grid")
    s.log(f"3-class grid start: backbones={' '.join(bbs)} extra args: {' '.join(extra)}")

    def recipe(b):
        t15 = ["--lr", "2e-5", "--weight-decay", "0.05"] if b in ("swin_base", "vit_base", "deit_base") else []
        return [*t15, "--aug-copies", "2"]

    for view in ("street", "aerial", "late", "dual"):
        for b in bbs:
            args = ["--head", "cls", "--levels", "3", "--view", view, "--model", b, "--out-dir", out, *recipe(b)]
            if view in ("street", "aerial"):
                args.append("--save-weights")
            s.train(f"{view} {b}", [*args, *extra])
    s.tool("cls_grid_tables.py", out)
    s.log(f"3-class grid finished: {out}/tables.md (with boosts), {out}/tables_argmax.md")


CROWD_RECIPE = []  # training settings shared by both heads; [] = run_ordinal defaults (lr 5e-5, wd 0.01, 1 copy)


def crowd(opts, extra):
    """
    5-class soft-label CE baseline vs CrowdLayer (VW+B on the individual raters), one backbone, four
    modalities: street and aerial (weights saved for late fusion), then late fusion and dual encoder,
    first for the baseline, then for the CrowdLayer. Ends with the comparison on argmax macro-F1.
    """
    out, m = opts.out_dir, opts.model
    s = Study(out, "crowd")
    s.log(f"CrowdLayer study start: model={m} recipe={' '.join(CROWD_RECIPE) or 'defaults'} "
          f"extra args: {' '.join(extra)}")
    for head in ("ce", "crowd"):
        for view in ("street", "aerial", "late", "dual"):
            args = ["--head", head, "--view", view, "--model", m, "--out-dir", out, *CROWD_RECIPE]
            if view in ("street", "aerial"):
                args.append("--save-weights")
            s.train(f"{head} {view}", [*args, *extra])
    s.tool("compare_crowd.py", out, "--model", m)
    s.log(f"CrowdLayer study finished: {out}/comparison.txt")


GLMM_METRICS = ["f1", "accuracy", "qwk", "recall", "amae"]  # amae = macro-averaged MAE (MAE^M)


def _rscript():
    """Command prefix that runs Rscript: RSCRIPT_BIN, PATH or Windows install (see reproduce.py), else the host R
    when this runs inside a Flatpak sandbox (e.g. the Flatpak VS Code terminal)."""
    import shutil
    if not os.environ.get("RSCRIPT_BIN") and not shutil.which("Rscript") \
            and os.path.exists("/.flatpak-info") and shutil.which("flatpak-spawn"):
        return ["flatpak-spawn", "--host", f"--directory={HERE}", "Rscript"]
    from reproduce import _resolve_rscript
    return [_resolve_rscript()]


def glmm(opts, extra):
    """
    Beta GLMM (glmm_walk.R) of the 3-class grid on all observations, one model per metric:
    1) fold-level metrics with the validation-tuned class boosts -> <out>/cls_grid_metrics_by_mode_fold.csv;
    2) for each metric: <out>/table2_glmm_contrasts_<metric>.csv (Holm-adjusted modality contrasts),
       figure8_paired_<metric>.csv/.png/.pdf (fold-level fusion - street differences),
       emmeans_by_modality_<metric>.csv/.png/.pdf, tableB1_anova_<metric>.csv,
       dharma_*_<metric> (diagnostics), forest_fusion_vs_street_<metric>.png/.pdf, glmm_<metric>.log.
    """
    out = opts.out_dir
    s = Study(out, "glmm")
    data = os.path.join(out, "cls_grid_metrics_by_mode_fold.csv")
    s.tool(os.path.join("tools", "make_cls_grid_glmm_input.py"), "--grid", opts.grid, "--out", data)
    rscript = _rscript()
    for m in opts.metrics:
        env = {"GLMM_RESPONSE": m, "GLMM_INPUT_CSV": data,
               "TABLE2_OUT_CSV": os.path.join(out, f"table2_glmm_contrasts_{m}.csv"),
               "FIG8_OUT_PNG": os.path.join(out, f"figure8_paired_{m}.png"),
               "FIG8_OUT_PDF": os.path.join(out, f"figure8_paired_{m}.pdf"),
               "ANOVA_OUT_CSV": os.path.join(out, f"tableB1_anova_{m}.csv")}
        log = os.path.join(out, f"glmm_{m}.log")
        # flatpak-spawn does not forward the environment: pass the variables explicitly
        cmd = ([*rscript[:-1], *[f"--env={k}={v}" for k, v in env.items()], rscript[-1]]
               if rscript[0] == "flatpak-spawn" else rscript) + ["glmm_walk.R"]
        s.log(f"[{m}] GLMM start")
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, cwd=HERE, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT).returncode
        if code != 0:
            s.log(f"[{m}] GLMM FAILED, see {log}")
            raise SystemExit(1)
        s.log(f"[{m}] done: {env['TABLE2_OUT_CSV']}, {env['FIG8_OUT_PNG']}, {log}")


def status(opts, extra):
    subprocess.run([PY, "run_status.py", opts.out_dir], cwd=HERE, check=True)


def main():
    ensure_environment()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="study", required=True)
    p = sub.add_parser("first-experiment", help="Swin street: ordinal head vs soft-label CE")
    p.add_argument("--model", default="swin_base")
    p.add_argument("--out-dir", default="results")
    p.set_defaults(func=first_experiment)
    p = sub.add_parser("finetune", help="full / frozen / lpft, then a learning-rate grid on the best")
    p.add_argument("--model", default="swin_base")
    p.add_argument("--out-dir", default=os.path.join("results", "finetune"))
    p.set_defaults(func=finetune)
    p = sub.add_parser("grid", help="backbones x views")
    p.add_argument("--backbones", nargs="+", default=BACKBONES, choices=BACKBONES)
    p.add_argument("--out-dir", default=os.path.join("results", "grid"))
    p.set_defaults(func=grid)
    p = sub.add_parser("classify", help="binned mean rating as image classification, 4 modalities")
    p.add_argument("--model", default="swin_base")
    p.add_argument("--levels", nargs="+", type=int, default=[3, 4], choices=[3, 4])
    p.add_argument("--out-dir", default=os.path.join("results", "classification"))
    p.set_defaults(func=classify)
    p = sub.add_parser("tune", help="hyperparameter search for 3-class Swin street (macro-F1)")
    p.add_argument("--model", default="swin_base")
    p.add_argument("--configs", type=int, default=15, help="random configurations besides the baseline")
    p.add_argument("--top", type=int, default=2, help="best configurations trained on the report folds")
    p.add_argument("--baseline-dir", default=os.path.join("results", "classification"))
    p.add_argument("--out-dir", default=os.path.join("results", "tuning"))
    p.add_argument("--report-only", action="store_true",
                   help="no training: rewrite ranking.md and comparison.md from the runs already saved")
    p.set_defaults(func=tune)
    p = sub.add_parser("cls-grid", help="3-class classifier for all backbones and modalities (t15 recipe, boosts)")
    p.add_argument("--backbones", nargs="+", default=BACKBONES, choices=BACKBONES)
    p.add_argument("--out-dir", default=os.path.join("results", "cls_grid"))
    p.set_defaults(func=cls_grid)
    p = sub.add_parser("crowd", help="5-class soft-label CE vs CrowdLayer (VW+B), 4 modalities, argmax macro-F1")
    p.add_argument("--model", default="swin_base")
    p.add_argument("--out-dir", default=os.path.join("results", "crowd"))
    p.set_defaults(func=crowd)
    p = sub.add_parser("glmm", help="beta GLMM of the 3-class grid: Holm modality contrasts + forest plot")
    p.add_argument("--metrics", nargs="+", default=["f1"], choices=GLMM_METRICS)
    p.add_argument("--grid", default=os.path.join("results", "cls_grid"))
    p.add_argument("--out-dir", default=os.path.join("results", "cls_grid", "significance"))
    p.set_defaults(func=glmm)
    p = sub.add_parser("report", help="regenerate one comparison per experiment (no training)")
    p.add_argument("--out-dir", default=os.path.join("results", "report"))
    p.set_defaults(func=report)
    p = sub.add_parser("status", help="completed folds of the grid")
    p.add_argument("--out-dir", default=os.path.join("results", "grid"))
    p.set_defaults(func=status)
    opts, extra = ap.parse_known_args()
    os.chdir(HERE)
    opts.func(opts, extra)


if __name__ == "__main__":
    main()
