"""Build the ToN physical-window catalog, embedding row map, and Arrow shards from ton_capture.py outputs."""

import argparse
import collections
import hashlib
import json
import struct
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[3] / "data/ToN/flow_sources"
SCHEMA = pa.schema(
    [
        ("unique_id", pa.int64()),
        ("flow_duration", pa.uint64()),
        ("burst_tokens", pa.list_(pa.list_(pa.uint16()))),
        ("directions", pa.list_(pa.bool_())),
        ("bytes", pa.list_(pa.uint32())),
        ("iats", pa.list_(pa.uint64())),
        ("counts", pa.list_(pa.uint32())),
        ("protocol", pa.uint16()),
        ("labels", pa.string()),
    ]
)


def read_window_tokens(path):
    with open(path, "rb") as f:
        while b := f.read(20):
            wid, dur, proto, n = struct.unpack("<QQHH", b)
            row = dict(
                window_id=wid,
                flow_duration=dur,
                protocol=proto,
                burst_tokens=[],
                directions=[],
                bytes=[],
                iats=[],
                counts=[],
            )
            for _ in range(n):
                d, by, iat, count, nt = struct.unpack("<BIQII", f.read(21))
                row["directions"].append(bool(d))
                row["bytes"].append(by)
                row["iats"].append(iat)
                row["counts"].append(count)
                row["burst_tokens"].append(list(struct.unpack("<" + "H" * nt, f.read(nt * 2))))
            yield row


def encoding_key(row):
    # These are all fields consumed by base_transformer; flow_duration, labels,
    # IP identities and stripped payload bytes are not passed to that model.
    hlen = {6: 12, 17: 6}[row["protocol"]]
    data = bytearray(struct.pack("<H", row["protocol"]))
    sizes = []
    for tok, d, by, iat, cnt in zip(
        row["burst_tokens"], row["directions"], row["bytes"], row["iats"], row["counts"]
    ):
        v = [t for j in range(0, len(tok), hlen + 6) for t in tok[j : j + hlen]]
        sizes.append(len(v))
        data.extend(struct.pack("<BIQII", d, by, int(iat * 1e-3), cnt, len(v)))
        data.extend(struct.pack("<" + "H" * len(v), *v))
    return hashlib.sha256(data).digest(), (len(sizes), max(sizes) + 1)


def build(captures, output, inventory):
    output.mkdir(parents=True, exist_ok=False)
    for name in ("catalog", "embedding_maps", "token_shards"):
        (output / name).mkdir()
    numeric = (DATA / "capture_metadata/numeric_header.txt").read_text().strip().split(",")
    seen = {}
    buffers = collections.defaultdict(list)
    shardnum = 0
    offset = 0
    receipts = []

    def flush(shape):
        nonlocal shardnum
        rows = buffers[shape]
        if not rows:
            return
        dest = output / "token_shards" / f"{shardnum:06d}_b{shape[0]}_l{shape[1]}.arrow"
        tmp = dest.with_suffix(".partial")
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        with pa.OSFile(str(tmp), "wb") as f:
            with pa.ipc.new_stream(f, SCHEMA) as writer:
                writer.write_table(table, max_chunksize=4096)
        tmp.replace(dest)
        buffers[shape] = []
        shardnum += 1

    for item in inventory:
        name = item["capture"]
        start = time.monotonic()
        csvpath = captures / name / (name + ".csv")
        tokenpath = captures / name / (name + ".tokens")
        ids = []
        mapping = []
        for row in read_window_tokens(tokenpath):
            k, shape = encoding_key(row)
            idx = seen.get(k)
            if idx is None:
                idx = len(seen)
                seen[k] = idx
                new = {k: v for k, v in row.items() if k != "window_id"}
                new.update(unique_id=idx, labels=str(idx))
                buffers[shape].append(new)
                if len(buffers[shape]) >= 4096:
                    flush(shape)
            mapping.append(idx)
            ids.append(row["window_id"])
        if len(ids) != item["accepted"]:
            raise ValueError(f"Unexpected token count for {name}")
        np.save(output / "embedding_maps" / (name + ".npy"), np.asarray(mapping, np.int64))
        np.save(output / "embedding_maps" / (name + ".window_ids.npy"), np.asarray(ids, np.int64))
        types = {k: pa.float64() for k in numeric}
        for k in [
            "window_id",
            "src_port",
            "dst_port",
            "start_time_ns",
            "end_time_ns",
            "first_time_ns",
            "last_time_ns",
            "packet_count",
            "time_inversions",
            "gt_mask",
            "gt_unknown_packets",
            "gt_ambiguous_packets",
            "gt_file",
            "gt_line",
            "bro_first_line",
        ]:
            types[k] = pa.int64()
        table = pacsv.read_csv(
            csvpath,
            read_options=pacsv.ReadOptions(use_threads=False, block_size=16 << 20),
            convert_options=pacsv.ConvertOptions(column_types=types),
        )
        np.testing.assert_array_equal(table["window_id"].to_numpy(), ids)
        family = "DoS" if name.startswith("normal_DoS_") else "DDoS"
        n = len(table)
        fields = {
            "capture": [name] * n,
            "source_capture": [
                f"Raw_datasets/network_data/Network_dataset_pcaps/normal_attack_pcaps/normal_{family}/{name}.pcap"
            ]
            * n,
            "flow_digest": [
                hashlib.sha256(f"{name}:{wid}:{sha}".encode()).hexdigest()
                for wid, sha in zip(ids, table["packet_sha256"].to_pylist())
            ],
            "new_position": np.arange(offset, offset + n, dtype=np.int64),
            "attack": np.where(table["gt_mask"].to_numpy() == 4, 2, 3),
            "unique_embedding_id": np.asarray(mapping, np.int64),
            # The ledger records the first matching connection, not a connection count.
            "bro_connections": np.full(n, -1, dtype=np.int64),
            "arrow_row": np.asarray(mapping, np.int64),
        }
        for k, v in fields.items():
            table = table.append_column(k, pa.array(v))
        duration = table["end_time_ns"].to_numpy() - table["start_time_ns"].to_numpy()
        if (duration < 0).any() or (duration > 120_000_000_000).any():
            raise ValueError(f"Invalid CIC window duration in {name}")
        pq.write_table(table, output / "catalog" / (name + ".parquet"), compression="zstd")
        r = {
            "capture": name,
            "accepted": n,
            "first_new_position": offset,
            "unique_embeddings_so_far": len(seen),
            "class_counts": {str(c): int((fields["attack"] == c).sum()) for c in [2, 3]},
            "seconds": time.monotonic() - start,
            "raw_truncated": item["truncated_capture"],
        }
        offset += n
        receipts.append(r)
        print(json.dumps(r), flush=True)
        del table, fields, ids, mapping
    for shape in sorted(buffers):
        flush(shape)
    meta = {
        "new_rows": offset,
        "unique_inputs": len(seen),
        "shards": shardnum,
        "captures": receipts,
        "flow_unit": "CICFlowMeter_120s_FIN_windows",
        "label_rule": "every_packet_covered_by_time_matched_unambiguous_target_GT",
        "cache_rule": "SHA256 of identical official effective inputs, same shape batching; no physical row removed",
    }
    (output / "catalog_complete.json").write_text(json.dumps(meta, indent=2))
    print(
        json.dumps(
            {"complete": True, "rows": offset, "unique_inputs": len(seen), "shards": shardnum}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--captures", type=Path, required=True, help="parent of the per-capture output directories"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for catalog, maps and shards"
    )
    args = parser.parse_args()
    manifest = json.loads((DATA / "capture_metadata/capture_receipts.json").read_text())
    build(args.captures, args.output, manifest)
