#!/usr/bin/env python3
"""Build reproducible scaffold-group CV folds strictly inside official train."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import random
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from subgraphboost.data import sha256  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--official-splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260829)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least two")
    return args


def read_molecules(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open("hiv/mapping/mol.csv.gz") as compressed:
            with gzip.GzipFile(fileobj=compressed) as uncompressed:
                rows = list(csv.DictReader(
                    io.TextIOWrapper(uncompressed, encoding="utf-8")))
    return [(int(row["HIV_active"]), row["smiles"]) for row in rows]


def scaffold_groups(molecules):
    try:
        from rdkit import Chem, RDLogger, __version__ as rdkit_version
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as error:
        raise SystemExit("RDKit is required to generate scaffold folds") from error

    groups = {}
    rejected = 0
    RDLogger.DisableLog("rdApp.error")
    for graph_id, (_, smiles) in enumerate(molecules):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            rejected += 1
            scaffold = "__RDKIT_REJECTED__:" + smiles
        else:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                mol=molecule, includeChirality=False)
        groups.setdefault(scaffold, []).append(graph_id)
    return groups, rejected, rdkit_version


def assign_groups(groups, labels, folds, seed):
    """Greedily balance graph, positive, and negative mass across whole groups."""
    if not groups:
        raise ValueError("no scaffold groups")
    total = sum(len(ids) for _, ids in groups)
    positives = sum(labels[index] for _, ids in groups for index in ids)
    negatives = total - positives
    if positives < folds or negatives < folds:
        raise ValueError("not enough examples of both classes for every fold")

    target = (total / folds, positives / folds, negatives / folds)
    rng = random.Random(seed)
    ordered = list(groups)
    rng.shuffle(ordered)
    ordered.sort(
        key=lambda item: max(
            len(item[1]) / target[0],
            sum(labels[index] for index in item[1]) / target[1],
            sum(1 - labels[index] for index in item[1]) / target[2]),
        reverse=True)

    assigned = [[] for _ in range(folds)]
    counts = [[0, 0, 0] for _ in range(folds)]
    for _, ids in ordered:
        group_pos = sum(labels[index] for index in ids)
        addition = (len(ids), group_pos, len(ids) - group_pos)

        def cost(fold):
            return sum(
                ((counts[fold][i] + addition[i]) / target[i]) ** 2
                for i in range(3))

        minimum = min(cost(fold) for fold in range(folds))
        choices = [fold for fold in range(folds) if cost(fold) == minimum]
        fold = rng.choice(choices)
        assigned[fold].extend(ids)
        for index, value in enumerate(addition):
            counts[fold][index] += value

    for ids in assigned:
        ids.sort()
        values = {labels[index] for index in ids}
        if values != {0, 1}:
            raise ValueError("generated a class-empty validation fold")
    return assigned


def build_document(molecules, all_groups, official_document, folds, seed,
                   archive_digest, official_digest, rejected, rdkit_version):
    if len(official_document.get("splits", [])) != 1:
        raise ValueError("expected exactly one official OGB split")
    official = official_document["splits"][0]
    official_train = set(official["train"])
    official_held_out = set(official["valid"]) | set(official["test"])
    if official_train & official_held_out:
        raise ValueError("official split overlaps")
    if official_train | official_held_out != set(range(len(molecules))):
        raise ValueError("official split does not cover all molecules")

    train_groups = []
    for scaffold, ids in all_groups.items():
        members = set(ids)
        if members <= official_train:
            train_groups.append((scaffold, ids))
        elif members <= official_held_out:
            continue
        else:
            raise ValueError(
                "a Bemis-Murcko scaffold crosses official train and held-out data")
    labels = [label for label, _ in molecules]
    validation_folds = assign_groups(train_groups, labels, folds, seed)
    if set().union(*map(set, validation_folds)) != official_train:
        raise RuntimeError("inner validation folds do not partition official train")

    held_out = sorted(official_held_out)
    splits = []
    fold_stats = []
    for fold, valid in enumerate(validation_folds):
        valid_set = set(valid)
        train = sorted(official_train - valid_set)
        splits.append({"seed": fold, "train": train, "valid": valid, "test": held_out})
        fold_stats.append({
            "fold": fold,
            "train_size": len(train),
            "train_positives": sum(labels[index] for index in train),
            "valid_size": len(valid),
            "valid_positives": sum(labels[index] for index in valid),
        })
    return {
        "schema": "ogbg-molhiv-inner-scaffold-cv/1",
        "protocol": (
            "five-fold stratified scaffold-group CV inside OGB official train; "
            "the split test field is the non-evaluated union of official valid and test"),
        "fold_count": folds,
        "assignment_seed": seed,
        "official_train_only_hpo": True,
        "official_split_sha256": official_digest,
        "source_archive_sha256": archive_digest,
        "rdkit_version": rdkit_version,
        "rdkit_rejected_smiles": rejected,
        "scaffold_count_all": len(all_groups),
        "scaffold_count_official_train": len(train_groups),
        "fold_stats": fold_stats,
        "splits": splits,
    }


def main():
    args = parse_args()
    molecules = read_molecules(args.archive)
    groups, rejected, rdkit_version = scaffold_groups(molecules)
    official = json.loads(args.official_splits.read_text(encoding="utf-8"))
    document = build_document(
        molecules, groups, official, args.folds, args.seed,
        sha256(args.archive), sha256(args.official_splits), rejected, rdkit_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    partial.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "fold_stats": document["fold_stats"],
        "rdkit_rejected_smiles": rejected,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
