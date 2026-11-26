# Exact Branch-and-Bound for Subgraph-Count Splits in Second-Order Tree Boosting

Code for the paper by Kentaro Nishioka and Ichigaku Takigawa.  Gradient
boosting with decision trees whose splits are subgraph-count thresholds
`c(p) > tau` (or subgraph presence).  At each node the best split is found
exactly by enumerating patterns with gSpan or GASTON and pruning with the
two-child Newton support bound of the paper.

## Requirements

- a C++17 compiler, `make` and `curl` (the build downloads GASTON)
- Python 3.10 or later with the packages in `requirements.txt`
  (NumPy for bound-gap; Matplotlib for the figures; Optuna only for the
  hyperparameter search)

## Build

```sh
make            # build/native/subgraph_split and build/native/libsubgraphboost.so
```

The first build downloads `gaston-1.1.tar.gz` from the GASTON page, checks its
SHA-256 digest and applies `patches/gaston-split-search.patch` under `build/`
(`make GASTON_ARCHIVE=path/to/gaston-1.1.tar.gz` uses a local copy).
`make WITH_GASTON=0` builds with gSpan only; `reproduce.py` then fails, because
all results of the paper were produced with GASTON (the default backend).  Both
enumerators return the same split (App. B.1); `--backend gspan` selects gSpan
in `subgraph_split`, `TrainConfig(backend="gspan")` in Python.

## Reproducing the paper

```sh
pip install -r requirements.txt
python reproduce.py data            # download and convert the datasets (minutes)
python reproduce.py counting        # Tables 1 and 2 (hours)
python reproduce.py molhiv          # Tables 3 and 4, from the selected hyperparameters (hours)
python reproduce.py pruning         # Fig. 1, Fig. 4 and the ratios of Sec. 5.2 (days)
python reproduce.py bound-gap       # App. B.5; uses the node states saved by pruning (about a day)
```

Each experiment command resumes from the results already in `results/` and
prints the reproduced values beside the paper's; rerunning a finished command
prints the table again.  Options: `--jobs N` (parallel fits, default all cores),
`--timing-jobs N` (parallel fits in the three timing repetitions of `pruning`,
default 11), `--cache-mb N` (memory for the retained patterns of each fit of
`counting`, `molhiv` and `tune`, default 32768 and 16384; only speed depends on
it), `--data DIR`, `--out DIR`.

The hyperparameter search of App. B.3 writes the selected configuration of each
mode and sampler seed to `results/tune/`.  Unless `--jobs` is given, it runs as
many trials in parallel as the paper (8 for sampler seeds 0-2, 11 for seeds 3
and 4), because the constant-liar TPE sampler depends on that number.
`molhiv --configs results/tune` then evaluates the searched configurations:

```sh
for mode in presence count; do for seed in 0 1 2 3 4; do
  python reproduce.py tune --mode $mode --seed $seed
done; done
python reproduce.py molhiv --configs results/tune --out results/tuned
```

The configurations selected in the paper are in `experiments/molhiv/configs/`.
The inner scaffold folds of the official training split are shipped in
`experiments/molhiv/inner-scaffold-5fold.json.gz`; `make_folds.py` regenerates
them with RDKit.

## Layout

```
reproduce.py               the entry point above
include/subgraphboost/, src/
                           C++ split search: enumeration (src/gspan, src/gaston),
                           support bound and split evaluation (src/core),
                           command line (src/cli) and the C library (src/session)
python/subgraphboost/      boosting, losses and metrics; loads libsubgraphboost.so
experiments/counting/      Tables 1-2
experiments/molhiv/        Tables 3-4 and the hyperparameter search
experiments/pruning/       Figures 1 and 4; saves the node states used by bound_gap
experiments/bound_gap/     App. B.5
vendor/gspan/, patches/    unmodified gSpan sources and the patches applied to
                           gSpan and GASTON at build time
```

## Split search options

`build/native/subgraph_split --help` lists the options of one split search on a
file of `graph_id gradient hessian` rows.  The ones that correspond to the
paper:

| option | paper |
| --- | --- |
| `--max-pattern-edges K` | pattern-size limit K |
| `--min-child-size L` | minimum child size l: both children hold at least l examples, so a pattern contained in fewer is pruned with its extensions (App. A.4); `min_child_size` in Python and in the configurations |
| `--lambda`, `--gamma` | L2 regularization lambda, split penalty gamma |
| `--min-child-hessian M` | minimum child Hessian weight m (App. A.4) |
| `--mode count` / `--mode presence` | count splits / presence splits |
| `--bound support` / `--bound hessian-weight` | the support bound B / its refinement under a minimum child Hessian (App. A.4; not used by `reproduce.py`).  Both are tightened by the minimum child size l when the node's Hessians are all equal or the support holds exactly l examples; between B_{m,l} and B every bound returns the same split (App. A.4) |
| `--no-prune` | exhaustive enumeration |
| `--bound-tightness-dump FILE` | exhaustive search writing the bound and the attainable gain of every pattern (App. B.5) |

Zero Hessians are allowed when `lambda > 0`.

## License

The code of this repository is under the MIT License (`LICENSE`).
`patches/gaston-split-search.patch` and `src/gaston/retained.inc` modify or
derive from GASTON and, like GASTON, are under
the GNU General Public License, version 2 (`LICENSE.GPL-2.0`); GASTON itself is not included.  A
build with GASTON links GPL-licensed code, so binaries built that way may be
distributed only under the GPL, version 2.  gSpan (`vendor/gspan`): see
`vendor/gspan/UPSTREAM.md`.
