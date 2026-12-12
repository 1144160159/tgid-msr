"""Reassemble the release from frozen row signal, statistics and netFound vectors."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.row_alignment import aligned_flows, extract_alignment, load_pt

ROOT = Path(__file__).resolve().parents[1]


def rebuild(ds, target):
    folder = ROOT / "data" / ds
    if target.exists():
        raise FileExistsError(target)
    if not target.parent.is_dir():
        raise FileNotFoundError(target.parent)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp)
        if ds == "ToN":
            from preprocessing.ton_windows_pt import build_pt

            src = folder / "flow_sources"

            def read(name):
                return json.loads((src / name).read_text())

            build_pt(
                read("preserve_complete.json"),
                read("catalog_complete.json"),
                load_pt(src / "preserved/other_eight_original_tensors.pt"),
                read("csv_complete.json"),
                out,
            )
        else:
            torch.save(aligned_flows(folder), out / "flows.pt")
        ref, fresh = load_pt(folder / "flows.pt"), load_pt(out / "flows.pt")
        if set(ref.keys()) != set(fresh.keys()):
            raise ValueError("PT fields differ")
        tested = []
        for key in ref.keys():
            a, b = ref[key], fresh[key]
            if torch.is_tensor(a):
                if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
                    raise ValueError(f"Different tensor: {key}")
                tested.append(key)
        os.rename(out, target)
    result = dict(
        dataset=ds,
        rows=len(ref.row_id),
        identical_tensor_fields=sorted(tested),
        stats_source="CIC window CSV and saved scale" if ds == "ToN" else "original dataset PT",
        embedding_source=(
            "window outputs and preserved eight-class tensors"
            if ds == "ToN"
            else "frozen row-aligned encoder outputs; exported from released PT"
        ),
    )
    (ROOT / "reports" / ("pt_rebuild_" + ds + ".json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(ds, "verified", len(tested), "tensor fields", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["Edge", "UNSW", "BoT", "CSE", "ToN"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--export-alignment",
        action="store_true",
        help="one-time frozen alignment import for the four historical PTs",
    )
    group.add_argument("--output", type=Path, help="new directory for reconstructed PT")
    args = parser.parse_args()
    if args.export_alignment:
        if args.dataset == "ToN":
            parser.error(
                "ToN already contains independent window embeddings and the original eight-class prefix"
            )
        extract_alignment(ROOT / "data" / args.dataset)
    else:
        rebuild(args.dataset, args.output.resolve())
