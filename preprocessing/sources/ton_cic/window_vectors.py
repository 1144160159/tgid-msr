"""Map deduplicated netFound shard embeddings back to every ToN physical window by encoder input ID."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np


def restore(catalog, shards, output):
    meta = json.loads((catalog / "catalog_complete.json").read_text())
    files = sorted(shards.glob("*.npz"))
    if len(files) != meta["shards"]:
        raise ValueError("Encoding shard count differs from the window catalog")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        unique = np.lib.format.open_memmap(directory / "unique.npy", mode="w+", dtype=np.float16,
                                           shape=(meta["unique_inputs"], 768))
        seen = np.zeros(len(unique), dtype=bool)
        for path in files:
            with np.load(path, allow_pickle=False) as part:
                ids, vectors = part["unique_ids"], part["embeddings"]
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids < 0).any()
                        or (ids >= len(unique)).any() or len(np.unique(ids)) != len(ids) or seen[ids].any()):
                    raise ValueError(f"Invalid or repeated encoding ID in {path}")
                if vectors.dtype != np.float16 or vectors.shape != (len(ids), 768) or not np.isfinite(vectors).all():
                    raise ValueError(f"Invalid netFound embeddings in {path}")
                unique[ids] = vectors
                seen[ids] = True
        if not seen.all():
            raise ValueError("Some window encodings are missing")
        final = directory / "new_embeddings"
        final.mkdir()
        window_vectors = np.lib.format.open_memmap(final / "embeddings.npy", mode="w+", dtype=np.float16,
                                                   shape=(meta["new_rows"], 768))
        offset = 0
        for rec in meta["captures"]:
            mapping = np.load(catalog / "embedding_maps" / (rec["capture"] + ".npy"), mmap_mode="r")
            if (mapping.shape != (rec["accepted"],) or mapping.dtype.kind not in "iu"
                    or offset != rec["first_new_position"] or (mapping < 0).any() or (mapping >= len(unique)).any()):
                raise ValueError(f"Invalid window mapping for {rec['capture']}")
            for start in range(0, len(mapping), 32768):
                ids = mapping[start:start + 32768]
                window_vectors[offset + start:offset + start + len(ids)] = unique[ids]
            offset += len(mapping)
        if offset != len(window_vectors):
            raise ValueError("Physical window count differs from the catalog")
        window_vectors.flush()
        # These new CIC windows have no row number in the original embedding archive.
        np.save(final / "global_rows.npy", np.full(offset, -1, np.int64))
        final.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True, help="directory of ton_embeddings.py NPZ outputs")
    parser.add_argument("--output", type=Path, required=True, help="new window embedding directory")
    args = parser.parse_args()
    restore(args.catalog, args.shards, args.output)
