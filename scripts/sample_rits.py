"""Sample the existing local benchmark with stable reaction IDs and raw coordinates.

This dataset is the original TSDiff benchmark, despite the local ts1x path.
No reference geometry is passed as a sampling condition.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.data.separate import separate

from megalodon.models.module import Graph3DInterpolantModel


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="data/rits_tsdiff.ckpt")
    parser.add_argument("--dataset", default="data/ts1x/processed/test_h.pt")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--device", default="cpu", help="PyTorch device for sampling")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if min(args.samples, args.steps, args.batch_size) <= 0:
        parser.error("samples, steps, and batch-size must be positive")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = dict(vars(args), output=str(args.output),
                      checkpoint_sha256=sha256(args.checkpoint), dataset_sha256=sha256(args.dataset),
                      dataset_identity="TSDiff original Grambow WB97X-D3 benchmark",
                      torch_version=torch.__version__, evaluation_weights="EMA")
    for execution_option in ("start_index", "end_index"):
        provenance.pop(execution_option)
    config_path = args.output / "sampling.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == provenance, "Output belongs to a different run"
    else:
        config_path.write_text(json.dumps(provenance, indent=2) + "\n")
    model = Graph3DInterpolantModel.load_from_checkpoint(
        args.checkpoint, map_location="cpu", weights_only=False, strict=True
    ).to(device).eval()
    data, slices = torch.load(args.dataset, map_location="cpu", weights_only=False)
    indices = [i for i, reverse in enumerate(data.augmented) if not reverse]
    if args.limit is not None:
        indices = indices[:args.limit]
    total_reactions = len(indices)
    assert 0 <= args.start_index <= total_reactions
    assert args.end_index is None or args.start_index <= args.end_index <= total_reactions
    indices = indices[args.start_index:args.end_index]
    started = time.monotonic()
    for count, idx in enumerate(indices):
        graph = separate(data.__class__, data, idx, slices, decrement=False)
        rid = int(graph.rxn_index)
        dest = args.output / f"rxn_{rid:05d}.npz"
        if dest.exists():
            with np.load(dest) as saved:
                assert saved["coordinates"].shape == (args.samples, graph.num_nodes, 3)
                assert np.isfinite(saved["coordinates"]).all()
            continue
        reference = graph.ts_coord.numpy().copy()
        # Coordinates in the processed data are evaluation targets, not inputs.
        graph.ts_coord = torch.zeros_like(graph.ts_coord)
        graph.r_coord = torch.zeros_like(graph.r_coord)
        graph.p_coord = torch.zeros_like(graph.p_coord)
        torch.manual_seed(args.seed + rid)
        generated = []
        with torch.inference_mode():
            for start in range(0, args.samples, args.batch_size):
                n = min(args.batch_size, args.samples - start)
                batch = Batch.from_data_list([graph.clone() for _ in range(n)]).to(device)
                result = model.sample(batch=batch, timesteps=args.steps, pre_format=True)
                generated.append(result["ts_coord"].reshape(n, graph.num_nodes, 3).cpu().numpy())
        coords = np.concatenate(generated)
        assert np.isfinite(coords).all()
        temporary = dest.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, coordinates=coords, reference=reference,
                                numbers=graph.numbers.numpy(), reaction_id=rid,
                                reaction_smiles=graph.id)
        temporary.replace(dest)
        print(f"{count + 1}/{len(indices)} reaction={rid} samples={len(coords)} "
              f"elapsed={time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
