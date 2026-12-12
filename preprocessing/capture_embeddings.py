"""Split registered PCAPs into bidirectional flows, extract header tokens, and compute 768-D embeddings."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.sources.packet_flows import (
    filter_classic_pcap_supported, pcap_endian_and_resolution, sample_icmp_flows,
    split_pcap_by_connection,
)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
NETFOUND = HERE / "sources/netFound"
TOOLS = NETFOUND / "pre_process_src"


def run(command, log):
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", "")))
    env["PYTHONPATH"] = os.pathsep.join((str(NETFOUND / "src"), env.get("PYTHONPATH", "")))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    with log.open("a") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def filter_capture(source, dest, program, log):
    with source.open("rb") as stream:
        magic = stream.read(4)
    is_pcapng = magic == b"\x0a\x0d\x0d\x0a"
    convert = False
    try:
        run([program, source, dest], log)
    except subprocess.CalledProcessError:
        dest.unlink(missing_ok=True)
        if is_pcapng:
            convert = True
        else:
            pcap_endian_and_resolution(magic)
            filter_classic_pcap_supported(source, dest)
    if is_pcapng and (convert or not dest.exists() or dest.stat().st_size <= 24):
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            classic = Path(folder) / "converted.pcap"
            run([shutil.which("editcap") or "editcap", "-F", "pcap", source, classic], log)
            dest.unlink(missing_ok=True)
            run([program, classic, dest], log)
    if "Cannot write a packet with a different link layer type" in log.read_text(errors="replace"):
        raise ValueError(f"Packet link type changed while filtering {source}")
    if not dest.is_file() or dest.stat().st_size <= 24:
        raise ValueError(f"No filtered packets in {dest}")
    with dest.open("rb") as stream:
        pcap_endian_and_resolution(stream.read(4))


def encode_capture(dataset, record, label, output, batch_size):
    import pyarrow.ipc as ipc

    name = record["staged_name"]
    stem = Path(name).stem
    source = DATA / record["path"]
    filtered = output / "filtered" / label / (stem + ".pcap")
    split = output / "split" / label / stem
    fields = output / "extracted" / label / stem
    shards = output / "final/shards" / label / stem
    arrow = output / "final/combined" / f"{label}__{stem}.arrow"
    vectors = output / "embeddings/netfound-base.pkl"
    log = output / "logs" / f"{label}__{stem}.log"
    output.mkdir(parents=True, exist_ok=False)
    for folder in (filtered.parent, split, fields, shards, arrow.parent, vectors.parent, log.parent):
        folder.mkdir(parents=True)

    program = TOOLS / ("1_filter" if dataset == "Edge" else "1_filter_preserve_link")
    filter_capture(source, filtered, program, log)
    counts = split_pcap_by_connection(filtered, split)
    if counts["flows"] != sum(1 for path in split.iterdir() if path.is_file()):
        raise ValueError("Split flow count differs from the capture")
    if label == "DDoS_ICMP":
        sampling = sample_icmp_flows(split)
        (output / "icmp_sampling.json").write_text(json.dumps(sampling, indent=2))
    flow_count = sum(1 for path in split.iterdir() if path.is_file())

    run([TOOLS / "3_field_extraction", split, fields, "0", "0"], log)
    extracted = sum(1 for path in fields.iterdir() if path.is_file())
    if not extracted:
        raise ValueError(f"No extracted flows for {source}")
    run([sys.executable, TOOLS / "Tokenize.py",
         "--conf_file", NETFOUND / "configs/DefaultConfigNoTCPOptions.json",
         "--input_dir", fields, "--output_dir", shards, "--label", "RESERVED_FILENAME",
         "--cores", "1", "--arrow_batch_size", "2000"], log)
    run([sys.executable, TOOLS / "CollectTokensInFiles.py", shards, arrow], log)
    with arrow.open("rb") as stream:
        rows = sum(batch.num_rows for batch in ipc.open_stream(stream))

    run([sys.executable, NETFOUND / "src/netFoundInference.py",
         "--model_name_or_path", DATA / "netFound-base", "--size", "base",
         "--train_dir", arrow.parent, "--output_file", vectors, "--output_dir", output / "inference_tmp",
         "--per_device_eval_batch_size", str(batch_size), "--dataloader_num_workers", "0",
         "--preprocessing_num_workers", "1", "--checkpoint_rows", "524288", "--bf16",
         "--overwrite_output_file"], output / "logs/inference.log")
    receipt = dict(label=label, source=str(source), combined_arrow=str(arrow), split_flows=flow_count,
                   extracted_flows=extracted, tokenized_rows=rows, dropped_by_tokenizer=extracted-rows,
                   embeddings=str(vectors))
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["Edge", "BoT", "CSE", "UNSW", "ToN"])
    parser.add_argument("capture", help="staged_name from captures.json")
    parser.add_argument("--output", type=Path, required=True, help="new working directory")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    folder = DATA / args.dataset
    captures = json.loads((folder / "captures.json").read_text())
    record = next((r for r in captures if r["staged_name"] == args.capture), None)
    if record is None:
        parser.error("capture absent from inventory")
    if args.dataset == "ToN" and {"normal_DoS", "normal_DDoS"}.intersection(Path(record["path"]).parts):
        parser.error("Use ton_capture.py for ToN DoS/DDoS time windows.")
    lineage = json.loads((folder / "flow_sources" / record["stage"] / "source_pcaps.json").read_text())
    label = next(r["label"] for r in lineage if r["staged_name"] == args.capture)
    encode_capture(args.dataset, record, label, args.output.resolve(), args.batch_size)


if __name__ == "__main__":
    main()
