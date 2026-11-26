#!/usr/bin/env python3
"""Hyperparameter search for ogbg-molhiv (App. B.3); optional, about a CPU-week.

One Optuna study per mode and sampler seed: multivariate TPE, 256 trials of
which the first 64 are random.  A trial fits the five inner folds for 100
rounds; its value is the maximum over rounds of the mean fold ROC-AUC.  The
official validation and test molecules are never used.  The best trial is
written to --write-config (the format of configs/*.json), which run.py then
evaluates.  The selected configurations of the paper are in configs/.
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

try:
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    from optuna.trial import TrialState
except ImportError as error:
    raise SystemExit("tune.py needs Optuna: pip install 'optuna>=4.0'") from error

HERE = Path(__file__).resolve().parent
FOLDS = 5
# Trials run in parallel in the study of the paper, per sampler seed.  With the
# constant liar, TPE samples depend on how many trials are running.
PAPER_JOBS = {0: 8, 1: 8, 2: 8, 3: 11, 4: 11}


def sample(trial, mode):
    # Same names and order of suggestions as the original study.
    params = {
        "mode": mode,
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.5, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 4),
        "max_pattern_edges": trial.suggest_int("maxpat", 1, 5),
        "min_child_size": trial.suggest_int("minsup", 5, 1000, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 1e2, log=True),
    }
    if trial.suggest_categorical("gamma_nonzero", (False, True)):
        params["gamma"] = trial.suggest_float("gamma", 1e-5, 10.0, log=True)
    else:
        params["gamma"] = 0.0
    if trial.suggest_categorical("min_child_hessian_nonzero", (False, True)):
        params["min_child_hessian"] = trial.suggest_float("min_child_hessian", 1e-3, 10.0, log=True)
    else:
        params["min_child_hessian"] = 0.0
    return params


def objective(a):
    def evaluate(trial):
        params = sample(trial, a.mode)
        with tempfile.TemporaryDirectory(dir=a.out) as work:
            work = Path(work)
            (work / "config.json").write_text(json.dumps(params))
            curves = []
            for fold in range(FOLDS):
                output = work / f"fold{fold}.json"
                argv = [sys.executable, str(HERE / "fit.py"), "--config", str(work / "config.json"),
                        "--data-dir", str(a.data_dir), "--fold", str(fold),
                        "--rounds", str(a.rounds), "--output", str(output)]
                if a.cache_mb:
                    argv += ["--cache-mb", str(a.cache_mb)]
                if a.library:
                    argv += ["--library", str(a.library)]
                result = subprocess.run(argv, capture_output=True, text=True)
                if result.returncode:
                    log = a.out / "failed" / f"trial{trial.number}-fold{fold}.stderr.txt"
                    log.parent.mkdir(exist_ok=True)
                    log.write_text(result.stderr)
                    raise subprocess.CalledProcessError(result.returncode, argv)
                curves.append(json.loads(output.read_text())["valid_roc_auc_curve"])
        means = [statistics.fmean(c[t] for c in curves) for t in range(a.rounds)]
        best = max(range(a.rounds), key=lambda t: (means[t], -t))
        trial.set_user_attr("params", params)
        trial.set_user_attr("selected_round", best + 1)
        return means[best]
    return evaluate


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--mode", choices=("presence", "count"), required=True)
    cli.add_argument("--sampler-seed", type=int, required=True)
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="study directory (resumable)")
    cli.add_argument("--trials", type=int, default=256)
    cli.add_argument("--rounds", type=int, default=100)
    cli.add_argument("--jobs", type=int, default=None,
                     help="trials in parallel (default: as in the paper, 8 for sampler "
                          "seeds 0-2 and 11 for seeds 3 and 4)")
    cli.add_argument("--cache-mb", type=int, default=None,
                     help="retained patterns per fit in MB (default: fit.py's)")
    cli.add_argument("--library", type=Path, default=None)
    cli.add_argument("--write-config", type=Path, default=None)
    a = cli.parse_args()
    if a.jobs is None:
        a.jobs = PAPER_JOBS.get(a.sampler_seed, 8)
    a.out.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(a.out / "study.journal")))
    sampler = optuna.samplers.TPESampler(
        seed=a.sampler_seed, n_startup_trials=64, n_ei_candidates=64,
        multivariate=True, group=True, constant_liar=True)
    study = optuna.create_study(
        study_name=f"molhiv-{a.mode}-seed{a.sampler_seed}", storage=storage,
        sampler=sampler, direction="maximize", load_if_exists=True)
    # Trials still RUNNING were cut off by an interruption of an earlier run
    # (one process runs a study).  They are marked failed, so that the sampler no
    # longer counts them as running, and do not count towards --trials.
    study_id = storage.get_study_id_from_name(study.study_name)
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        trial_id = storage.get_trial_id_from_study_id_trial_number(study_id, trial.number)
        storage.set_trial_user_attr(trial_id, "interrupted", True)
        storage.set_trial_state_values(trial_id, TrialState.FAIL)
    # As in the study of the paper, --trials counts every other trial, failed
    # ones included; their stderr is kept in --out/failed.
    counted = [t for t in study.get_trials(deepcopy=False) if not t.user_attrs.get("interrupted")]
    remaining = max(0, a.trials - len(counted))
    if remaining:
        study.optimize(objective(a), n_trials=remaining, n_jobs=a.jobs,
                       catch=(subprocess.CalledProcessError,))
    failed = [t for t in study.get_trials(deepcopy=False, states=(TrialState.FAIL,))
              if not t.user_attrs.get("interrupted")]
    if failed:
        print(f"{len(failed)} trials failed; see {a.out / 'failed'}", file=sys.stderr)
    best = study.best_trial
    print(json.dumps({"trial": best.number, "cv_roc_auc": best.value,
                      "round": best.user_attrs["selected_round"],
                      "params": best.user_attrs["params"]}, indent=1))
    if a.write_config:
        a.write_config.write_text(json.dumps(best.user_attrs["params"], indent=2) + "\n")


if __name__ == "__main__":
    main()
