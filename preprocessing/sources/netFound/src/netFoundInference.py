"""
netFound inference script for extracting embeddings from an Arrow dataset.

This script loads a pretrained netFound checkpoint, encodes every example in
the input dataset, and saves a pickle file containing `(embeddings, labels)`.

Example:
    python src/netFoundInference.py \
        --model_name_or_path /path/to/checkpoint \
        --size small \
        --train_dir /path/to/arrow/dataset \
        --output_file /path/to/embeddings.pkl \
        --output_dir ./netfound_inference \
        --per_device_eval_batch_size 64 \
        --dataloader_num_workers 8 \
        --bf16
"""

import os
import pickle
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from torch.distributed.elastic.multiprocessing.errors import record
from tqdm.auto import tqdm
from transformers import HfArgumentParser, TrainingArguments

from modules import utils
from modules.netFoundDataCollator import SimpleDataCollator
from modules.netFoundModels import netFoundLanguageModelling
from modules.netFoundTokenizer import netFoundTokenizer


@dataclass
class InferenceArguments:
    output_file: str = field(
        metadata={"help": "Path to the output pickle file for (embeddings, labels)."}
    )
    overwrite_output_file: bool = field(
        default=False,
        metadata={"help": "Overwrite output_file if it already exists."},
    )
    checkpoint_rows: int = field(
        default=524288,
        metadata={
            "help": (
                "Persist an atomic, resumable part after approximately this "
                "many rows. Set to 0 to disable checkpointing."
            )
        },
    )
    skip_final_merge: bool = field(
        default=False,
        metadata={
            "help": (
                "Stop after all atomic checkpoint parts are complete. This "
                "avoids materialising a large legacy single-pickle artifact."
            )
        },
    )


def encode_batch(batch, model):
    device = next(model.base_transformer.parameters()).device
    dtype = next(model.base_transformer.parameters()).dtype

    with torch.inference_mode():
        batch_size, seq_len = batch["input_ids"].shape
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

        outputs = model.base_transformer(
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            position_ids=position_ids,
            direction=batch["direction"].to(device, dtype=dtype, non_blocking=True),
            iats=batch["iats"].to(device, dtype=dtype, non_blocking=True),
            bytes=batch["bytes"].to(device, dtype=dtype, non_blocking=True),
            pkt_count=batch["pkt_count"].to(device, dtype=dtype, non_blocking=True),
            protocol=batch["protocol"].to(device, non_blocking=True),
            dataset_burst_sizes=batch["dataset_burst_sizes"].to(device, non_blocking=True),
            return_dict=True,
        ).last_hidden_state
        # The downstream TGID-MSR artifact stores netFound features as FP16.
        # Convert before moving to CPU so large datasets do not retain an
        # unnecessary FP32 copy for every batch.
        embeddings = torch.mean(outputs, dim=1).to(
            device="cpu", dtype=torch.float16
        )

    labels = batch.get("labels")
    if labels is None:
        return embeddings, None
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().tolist()
    else:
        labels = list(labels)
    return embeddings, labels


def _encode_batch_worker(slot, batch, model, results):
    results[slot] = encode_batch(batch, model)


def iter_embeddings(data_loader, models):
    if not models:
        raise ValueError("No models were provided for inference.")

    iterator = iter(data_loader)
    round_idx = 0
    total_rounds = (len(data_loader) + len(models) - 1) // len(models)

    progress = tqdm(total=total_rounds, desc="Extracting embeddings")
    while True:
        batches = []
        for _ in range(len(models)):
            try:
                batches.append(next(iterator))
            except StopIteration:
                break
        if not batches:
            break

        results = [None] * len(batches)
        threads = []
        for idx, batch in enumerate(batches):
            worker = threading.Thread(
                target=_encode_batch_worker,
                args=(idx, batch, models[idx], results),
            )
            worker.start()
            threads.append(worker)

        for worker in threads:
            worker.join()

        for result in results:
            if result is None:
                raise RuntimeError("An embedding worker exited without a result")
            yield result

        round_idx += 1
        progress.update(1)
        if round_idx % 50 == 0:
            torch.cuda.empty_cache()

    progress.close()



PART_RE = re.compile(r"^part-(\d{12})-(\d{12})\.pkl$")


def completed_parts(parts_dir, expected_rows):
    """Return atomic checkpoint parts and their contiguous completed prefix."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    for tmp_path in parts_dir.glob("*.tmp"):
        tmp_path.unlink()

    parts = []
    for path in sorted(parts_dir.glob("part-*.pkl")):
        match = PART_RE.match(path.name)
        if match is None:
            continue
        start, end = map(int, match.groups())
        parts.append((start, end, path))

    offset = 0
    for start, end, path in parts:
        if start != offset or end <= start or end > expected_rows:
            raise RuntimeError(
                f"Invalid checkpoint sequence at {path}: "
                f"expected start {offset}, got [{start}, {end})"
            )
        if path.stat().st_size == 0:
            raise RuntimeError(f"Empty checkpoint part: {path}")
        offset = end
    return parts, offset


def save_part(parts_dir, start, embeddings, labels):
    embeddings = torch.cat(embeddings, dim=0).contiguous()
    end = start + embeddings.shape[0]
    path = parts_dir / f"part-{start:012d}-{end:012d}.pkl"
    tmp_path = path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as handle:
        pickle.dump((embeddings, labels), handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
    return end, path


def extract_to_parts(data_loader, models, parts_dir, start_row, checkpoint_rows):
    """Encode remaining rows while bounding RAM and persisting restart points."""
    part_embeddings = []
    part_labels = None
    buffered_rows = 0
    offset = start_row

    for embeddings, labels in iter_embeddings(data_loader, models):
        part_embeddings.append(embeddings)
        buffered_rows += embeddings.shape[0]
        if labels is not None:
            if part_labels is None:
                part_labels = []
            part_labels.extend(labels)

        if buffered_rows >= checkpoint_rows:
            offset, path = save_part(
                parts_dir, offset, part_embeddings, part_labels
            )
            print(f"CHECKPOINT rows={offset} path={path}", flush=True)
            part_embeddings = []
            part_labels = None
            buffered_rows = 0

    if part_embeddings:
        offset, path = save_part(parts_dir, offset, part_embeddings, part_labels)
        print(f"CHECKPOINT rows={offset} path={path}", flush=True)
    return offset


def merge_parts(parts, expected_rows, output_path):
    """Create the legacy single-pickle artifact after all restartable parts exist."""
    if not parts:
        raise RuntimeError("No embedding checkpoint parts were produced")

    final_embeddings = None
    final_labels = None
    for start, end, path in parts:
        with path.open("rb") as handle:
            embeddings, labels = pickle.load(handle)
        if embeddings.shape[0] != end - start:
            raise RuntimeError(
                f"Checkpoint row mismatch in {path}: "
                f"{embeddings.shape[0]} != {end - start}"
            )
        if final_embeddings is None:
            final_embeddings = torch.empty(
                (expected_rows, embeddings.shape[1]), dtype=embeddings.dtype
            )
        final_embeddings[start:end].copy_(embeddings)
        if labels is not None:
            if len(labels) != end - start:
                raise RuntimeError(f"Checkpoint label mismatch in {path}")
            if final_labels is None:
                final_labels = []
            final_labels.extend(labels)
        del embeddings, labels

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        pickle.dump(
            (final_embeddings, final_labels),
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, output_path)
    return final_embeddings.shape


@record
def main():
    parser = HfArgumentParser(
        (utils.ModelArguments, utils.CommonDataTrainingArguments, TrainingArguments, InferenceArguments)
    )
    model_args, data_args, training_args, inference_args = parser.parse_args_into_dataclasses()

    utils.LOGGING_LEVEL = training_args.get_process_log_level()
    logger = utils.get_logger(name=__name__)

    if data_args.streaming:
        raise NotImplementedError("Streaming mode for inference is not implemented.")
    if data_args.max_train_samples is not None:
        data_args.max_train_samples = int(data_args.max_train_samples)

    model_path = model_args.model_name_or_path
    output_path = Path(inference_args.output_file)

    if model_path is None:
        raise ValueError("Provide --model_name_or_path for inference.")
    if not Path(data_args.train_dir).exists():
        raise FileNotFoundError(f"Data path does not exist: {data_args.train_dir}")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {model_path}")
    if output_path.exists() and not inference_args.overwrite_output_file:
        raise FileExistsError(
            f"Output file already exists: {output_path}. "
            "Use --overwrite_output_file to replace it."
        )

    logger.warning(f"model_args: {model_args}")
    logger.warning(f"data_args: {data_args}")
    logger.warning(f"training_args: {training_args}")
    logger.warning(f"inference_args: {inference_args}")

    config = utils.update_config(model_args, data_args, training_args, config=None)
    config.pretraining = False
    dtype = torch.bfloat16 if (training_args.bf16 or training_args.bf16_full_eval) else torch.float32

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPUs are available. netFoundInference requires CUDA.")
    logger.warning(
        f"Using {num_gpus} visible GPU(s) with dtype="
        f"{dtype}."
    )

    models = []
    for gpu_idx in range(num_gpus):
        model = netFoundLanguageModelling.from_pretrained(
            model_path,
            config=config,
        )
        model.to(device=f"cuda:{gpu_idx}", dtype=dtype)
        if config.compile:
            model.base_transformer = torch.compile(
                model.base_transformer,
                mode="max-autotune",
            )
        model.eval()
        models.append(model)
    torch.cuda.empty_cache()

    load_args = replace(data_args, test_dir=data_args.train_dir)
    dataset, _ = utils.load_train_test_datasets(logger, load_args)
    if len(dataset) == 0:
        raise ValueError("Inference dataset is empty after applying max_train_samples.")

    tokenizer = netFoundTokenizer(config=config)
    tokenizer.pretraining = True
    tokenizer.raw_labels = "labels" in dataset.column_names

    map_kwargs = {
        "function": tokenizer,
        "batched": True,
    }
    if not data_args.streaming:
        map_kwargs["num_proc"] = (
            data_args.preprocessing_num_workers or utils.get_90_percent_cpu_count()
        )
        if data_args.overwrite_cache is not None:
            map_kwargs["load_from_cache_file"] = not data_args.overwrite_cache

    logger.warning("Tokenizing inference dataset")
    dataset = dataset.map(**map_kwargs)
    columns_to_remove = [
        column
        for column in ("burst_tokens", "directions", "counts")
        if column in dataset.column_names
    ]
    dataset = dataset.remove_columns(columns_to_remove)

    total_rows = len(dataset)
    parts_dir = output_path.parent / f"{output_path.name}.parts"
    parts, resume_row = completed_parts(parts_dir, total_rows)
    if resume_row:
        logger.warning(
            f"Resuming inference at row {resume_row:,} of {total_rows:,} "
            f"from {len(parts)} checkpoint part(s)"
        )
    remaining_dataset = dataset.select(range(resume_row, total_rows))

    loader_kwargs = {
        "dataset": remaining_dataset,
        "batch_size": training_args.per_device_eval_batch_size,
        "num_workers": training_args.dataloader_num_workers,
        "pin_memory": True,
        "drop_last": False,
        "collate_fn": SimpleDataCollator(pad_token_id=tokenizer.pad_token_id),
    }
    if training_args.dataloader_num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        # Keep only one prefetched batch per worker.  Large inference batches
        # otherwise pin several additional host-memory copies while the H200
        # still has ample device memory.
        loader_kwargs["prefetch_factor"] = 1
    if len(remaining_dataset):
        data_loader = torch.utils.data.DataLoader(**loader_kwargs)
        checkpoint_rows = inference_args.checkpoint_rows
        if checkpoint_rows <= 0:
            checkpoint_rows = len(remaining_dataset)
        completed_row = extract_to_parts(
            data_loader,
            models,
            parts_dir,
            resume_row,
            checkpoint_rows,
        )
        if completed_row != total_rows:
            raise RuntimeError(
                f"Inference row count mismatch: wrote {completed_row}, "
                f"expected {total_rows}"
            )

    parts, completed_row = completed_parts(parts_dir, total_rows)
    if completed_row != total_rows:
        raise RuntimeError(
            f"Checkpoint row count mismatch: {completed_row} != {total_rows}"
        )
    if inference_args.skip_final_merge:
        logger.warning(
            f"Completed {len(parts)} embedding checkpoint part(s) covering "
            f"{total_rows:,} rows; skipping legacy final merge"
        )
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shape = merge_parts(parts, total_rows, output_path)
    logger.warning(f"Saved embeddings with shape {tuple(shape)} to {output_path}")


if __name__ == "__main__":
    main()
