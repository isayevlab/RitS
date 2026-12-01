"""Compute explicit symmetry-aware RMSD distributions without hiding chirality.

All atoms; atom permutations must preserve both reactant and product graphs.
Save proper-rotation RMSD and reflection-allowed RMSD separately, in angstrom.
Report pooled draws and best-of-100 separately. No geometry optimization.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem


def permutations(smiles):
    sides = []
    for side in smiles.split(">>"):
        mol = Chem.MolFromSmarts(side)
        mapping = np.array([atom.GetAtomMapNum() for atom in mol.GetAtoms()]) - 1
        assert set(mapping) == set(range(len(mapping)))
        inverse = np.argsort(mapping)
        matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=100000)
        assert len(matches) < 100000, "Symmetry enumeration truncated"
        sides.append({tuple(mapping[np.array(match)[inverse]]) for match in matches})
    common = sorted(sides[0] & sides[1])
    assert common, "No common reaction automorphism"
    return np.array(common)


def aligned_rmsd(samples, reference, allow_reflection=False):
    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    x = x - x.mean(axis=-2, keepdims=True)
    y = y - y.mean(axis=-2, keepdims=True)
    u, _, vt = np.linalg.svd(np.swapaxes(x, -1, -2) @ y)
    if not allow_reflection:
        u = u.copy()
        u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    rotation = u @ vt
    return np.sqrt(np.mean(np.sum((x @ rotation - y) ** 2, axis=-1), axis=-1))


def evaluate(path):
    with np.load(path) as d:
        coords, reference = d["coordinates"], d["reference"]
        assert np.isfinite(coords).all() and len(coords) == 100
        perms = permutations(str(d["reaction_smiles"]))
        scores = {}
        for name, reflect in (("proper_rotation", False), ("reflection_allowed", True)):
            best = np.full(len(coords), np.inf)
            for perm in perms:
                best = np.minimum(best, aligned_rmsd(coords[:, perm], reference, reflect))
            scores[name] = best
        return int(d["reaction_id"]), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    files = sorted(args.directory.glob("rxn_*.npz"))
    if args.limit:
        files = files[:args.limit]
    assert files
    values = {"proper_rotation": [], "reflection_allowed": []}
    ids = []
    for i, path in enumerate(files):
        rid, scores = evaluate(path)
        ids.append(rid)
        for name in values:
            values[name].append(scores[name])
        if i % 100 == 0:
            print(f"Evaluated {i + 1}/{len(files)}", flush=True)
    summary = {"reactions": len(ids), "samples_per_reaction": 100,
               "protocol": __doc__.strip(), "statistics": {},
               "normalization": "RMSD divides squared displacement by N atoms; coordinate RMSE divides by 3N",
               "coordinate_rmse_statistics": {},
               "published_comparison_caveat": "GoFlow SI uses 3N and ignores chirality; its element-based atom matching differs from these graph-preserving permutations."}
    for name, rows in values.items():
        matrix = np.stack(rows)
        values[name] = matrix
        summary["statistics"][name] = {
            "mean_all_samples": float(matrix.mean()),
            "median_all_samples": float(np.median(matrix)),
            "mean_best_of_100": float(matrix.min(axis=1).mean()),
            "median_best_of_100": float(np.median(matrix.min(axis=1))),
            "fraction_samples_below_0.1": float((matrix < .1).mean()),
        }
        coordinate = matrix / np.sqrt(3)
        summary["coordinate_rmse_statistics"][name] = {
            "mean_all_samples": float(coordinate.mean()),
            "median_all_samples": float(np.median(coordinate)),
            "mean_best_of_100": float(coordinate.min(axis=1).mean()),
            "median_best_of_100": float(np.median(coordinate.min(axis=1))),
        }
    np.savez_compressed(args.directory / "rmsd.npz", reaction_ids=ids, **values)
    (args.directory / "rmsd_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
