#!/usr/bin/env python3
"""Reproduce one result of the paper.

    python reproduce.py data                download and convert the datasets
    python reproduce.py counting            Tables 1 and 2
    python reproduce.py molhiv              Tables 3 and 4
    python reproduce.py pruning             Fig. 1, Fig. 4 and the ratios of Sec. 5.2
    python reproduce.py bound-gap           App. B.5 (after pruning)
    python reproduce.py tune --mode count --seed 0
                                            hyperparameter search of App. B.3
    python reproduce.py molhiv --configs results/tune
                                            Tables 3 and 4 from the searched configurations

Every experiment command builds the C++ code if needed, resumes from the
results already in --out, and prints the reproduced values beside the paper's.  Rerunning a
finished command only prints the table again.
"""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
LIBRARY = ROOT / "build" / "native" / "libsubgraphboost.so"
SEARCH_BINARY = ROOT / "build" / "native" / "subgraph_split"
MOLHIV_URL = "http://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/hiv.zip"
COUNTING_URL = ("https://raw.githubusercontent.com/leichen2018/"
                "GNN-Substructure-Counting/main/synthetic/data/")
COUNTING_FILES = [f"dataset{d}{suffix}" for d in (1, 2)
                  for suffix in (".bin", "_train.txt", "_val.txt", "_test.txt")]


def python(script, *args, check=True):
    code = subprocess.run([sys.executable, str(EXPERIMENTS / script), *map(str, args)]).returncode
    if code and check:
        raise SystemExit(f"{script} failed (exit code {code})")
    return code


def build(jobs):
    # make rebuilds only what changed, so edited sources are never measured stale.
    subprocess.run(["make", "-C", str(ROOT), f"-j{jobs or os.cpu_count()}"], check=True)


def fetch(url, path):
    if path.exists() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url, flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    partial.replace(path)


def data(a):
    """The prepare scripts check the SHA-256 of every downloaded file."""
    raw = a.data / "raw"
    fetch(MOLHIV_URL, raw / "hiv.zip")
    for name in COUNTING_FILES:
        fetch(COUNTING_URL + name, raw / name)
    molhiv = a.data / "ogbg-molhiv"
    # metadata.json is written last, so without it the other files are from an
    # interrupted conversion and are removed before converting again.
    if not (molhiv / "metadata.json").exists():
        for name in ("graphs.gsp", "labels.tsv", "splits.json"):
            (molhiv / name).unlink(missing_ok=True)
        python("molhiv/prepare.py", "--archive", raw / "hiv.zip", "--output-dir", molhiv)
    folds = molhiv / "inner-scaffold-5fold.json"
    if not folds.exists():
        # Shipped because make_folds.py needs RDKit; it regenerates this file.
        partial = folds.with_suffix(".json.part")
        with gzip.open(EXPERIMENTS / "molhiv" / "inner-scaffold-5fold.json.gz") as source, \
                partial.open("wb") as out:
            shutil.copyfileobj(source, out)
        partial.replace(folds)
    seeds = json.loads((EXPERIMENTS / "pruning" / "grid.json").read_text())["subsample_seeds"]
    subsamples = molhiv / "subsamples"
    if not all((subsamples / f"subsample-s{seed}.json").exists() for seed in seeds):
        python("pruning/make_subsamples.py", "--data-dir", molhiv, "--out-dir", subsamples,
               "--seeds", *seeds)
    for d in (1, 2):
        out = a.data / "counting" / f"dataset{d}"
        if not (out / "metadata.json").exists():
            python("counting/prepare.py", "--dataset", d, "--source-dir", raw, "--output-dir", out)
    print("data ready in", a.data)


def cache(a):
    return ["--cache-mb", a.cache_mb] if a.cache_mb else []


def counting(a):
    python("counting/run.py", "--data-root", a.data / "counting", "--out", a.out / "counting",
           "--jobs", a.jobs or os.cpu_count(), *cache(a), "--library", LIBRARY)


def molhiv(a):
    python("molhiv/run.py", "--data-dir", a.data / "ogbg-molhiv", "--out", a.out / "molhiv",
           "--configs", a.configs, "--jobs", a.jobs or os.cpu_count(), *cache(a),
           "--library", LIBRARY)


def pruning(a):
    molhiv = a.data / "ogbg-molhiv"
    failed = []
    for rep in (0, 1, 2, 3):
        # Repetition 0 counts pattern visits and saves node states for
        # bound-gap; repetitions 1 to 3 measure time with fewer concurrent fits.
        # A repetition with failed fits does not stop the others; rerunning the
        # command runs only the failed fits again.
        jobs = (a.jobs or os.cpu_count()) if rep == 0 else a.timing_jobs
        if python("pruning/run_grid.py", "--data-dir", molhiv, "--subsample-dir", molhiv / "subsamples",
                  "--out", a.out / "pruning", "--rep", rep, "--jobs", jobs, "--library", LIBRARY,
                  check=False):
            failed.append(rep)
    summarized = python("pruning/summarize.py", "--runs", a.out / "pruning", "--out", a.out / "pruning",
                        check=False)
    if failed:
        raise SystemExit(f"pruning/run_grid.py failed in repetitions {failed}")
    if summarized:
        raise SystemExit(f"pruning/summarize.py failed (exit code {summarized})")


def bound_gap(a):
    if not (a.out / "pruning" / "rep0").exists():
        raise SystemExit("bound-gap uses the node states saved by 'reproduce.py pruning'")
    python("bound_gap/run.py", "--runs", a.out / "pruning" / "rep0", "--out", a.out / "bound_gap",
           "--search-binary", SEARCH_BINARY, "--graphs", a.data / "ogbg-molhiv" / "graphs.gsp",
           "--jobs", a.jobs or os.cpu_count())
    python("bound_gap/summarize.py", "--results", a.out / "bound_gap" / "results.jsonl")


def tune(a):
    name = f"{a.mode}-seed{a.seed}"
    # Without --jobs, tune.py runs as many trials in parallel as the paper did.
    jobs = ["--jobs", a.jobs] if a.jobs else []
    python("molhiv/tune.py", "--mode", a.mode, "--sampler-seed", a.seed,
           "--data-dir", a.data / "ogbg-molhiv", "--out", a.out / "tune" / name,
           *jobs, *cache(a), "--library", LIBRARY,
           "--write-config", a.out / "tune" / f"{name}.json")


COMMANDS = {"data": data, "counting": counting, "molhiv": molhiv, "pruning": pruning,
            "bound-gap": bound_gap, "tune": tune}


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                  formatter_class=argparse.RawDescriptionHelpFormatter,
                                  epilog="\n".join(__doc__.splitlines()[2:]))
    cli.add_argument("command", choices=COMMANDS)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    cli.add_argument("--jobs", type=int, default=None,
                     help="parallel fits (default: all cores; tune: the trials in "
                          "parallel of the paper)")
    cli.add_argument("--timing-jobs", type=int, default=11,
                     help="parallel fits in the timing repetitions of pruning")
    cli.add_argument("--cache-mb", type=int, default=None,
                     help="counting, molhiv and tune: retained patterns per fit in MB "
                          "(default 32768 for counting, 16384 for molhiv and tune); only "
                          "speed depends on it.  The pruning grid keeps the setting of the "
                          "paper, because it measures time")
    cli.add_argument("--configs", type=Path, default=EXPERIMENTS / "molhiv" / "configs",
                     help="molhiv only: configurations to evaluate, e.g. results/tune")
    cli.add_argument("--mode", choices=("presence", "count"), help="tune only")
    cli.add_argument("--seed", type=int, help="tune only: sampler seed")
    a = cli.parse_args()
    if a.command == "tune" and (a.mode is None or a.seed is None):
        cli.error("tune needs --mode and --seed")
    if a.command != "data":
        build(a.jobs)
    COMMANDS[a.command](a)


if __name__ == "__main__":
    main()
