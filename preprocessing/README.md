# Model Input Preprocessing

Run the commands below from the package root. Data reconstruction and inference use two Python environments: the base environment (`requirements.txt`, see [tested environment](../configs/tested_environment.json)) runs PyTorch and tabular utilities, while raw flow encoding uses the `netFound` environment (`sources/netFound/requirements.txt`). The bundled BoT replay consumes the pre-assembled inputs documented in [DATA_PIPELINE.md](../reproducibility/DATA_PIPELINE.md).

## Code Overview

Evaluation reads pre-aligned `data/<dataset>/flows.pt` tensors. See [assemble_pt.py](assemble_pt.py) for how each dataset aligns statistical rows with frozen flow embeddings:

| Dataset | Row Definition | Statistical-to-Embedding Alignment |
| --- | --- | --- |
| BoT, CSE, Edge, UNSW | One row from the parent statistical `.pt` | [row_alignment.py](row_alignment.py) reads the archived row mapping, pairing `msg[i]`, timestamp/validity flags, and `netfound.npy[i]` while checking row continuity, row counts, and 768-D width. Validity follows `alignment_valid[i]`. |
| ToN | Original record (8 classes) or CIC bidirectional time window (DoS/DDoS) | [ton_windows_pt.py](ton_windows_pt.py) restores the 8 original classes and aligns DoS/DDoS windows by capture file and window ID, looking up embeddings via the window-to-input mapping while preserving one `.pt` row per physical window. |

To generate flow embeddings from raw packets, see [capture_embeddings.py](capture_embeddings.py) (packet filtering, bidirectional five-tuple splitting, header extraction, tokenization, and frozen `netFound` inference). For ToN DoS/DDoS, [ton_capture.py](ton_capture.py) segments CIC time windows first so statistics and tokens share the same packets. See [sources/README.md](sources/README.md) for low-level source modules.

## Entry Points by Input

| Input | Script | Output |
| --- | --- | --- |
| Registered PCAP | [capture_embeddings.py](capture_embeddings.py) | Filters, splits flows, extracts headers, tokenizes to Arrow, runs frozen `netFound`, and writes flow embeddings and packet counts. |
| ToN DoS/DDoS PCAP & annotations | [ton_capture.py](ton_capture.py) | Computes CIC window statistics and header tokens per capture. |
| ToN window CSVs & tokens | [catalog.py](sources/ton_cic/catalog.py) | Builds the global physical-window catalog, window-to-embedding row map, and deduplicated Arrow shards. |
| ToN 8-class records & window catalog | [ton_csv.py](ton_csv.py) | Reconstructs the full statistical CSV. |
| ToN deduplicated Arrow shards | [ton_embeddings.py](ton_embeddings.py) | Runs local `netFound` inference on each unique input shard. |
| ToN shard `.npz` & window map | [window_vectors.py](sources/ton_cic/window_vectors.py) | Expands deduplicated 768-D embeddings back to every physical window in catalog order. |
| CSV, scalers, row map | [build_features.py](build_features.py) | Rebuilds numeric, transport, and host views. |
| Labels, memberships, timestamps | [build_splits.py](build_splits.py) | Rebuilds supervised labels and ordered train/validation/test row IDs. |
| Statistics, alignment, embeddings | [assemble_pt.py](assemble_pt.py) | Reassembles `flows.pt` into a new directory. |

## Example Commands

The scripts expect the registered external assets under `data/`, including metadata, CSVs, aligned inputs and row ledgers. From the package root, link that directory and create the output directories once:

```bash
ln -s /path/to/assets/data data
mkdir -p reports outputs
```

Feature, split and tensor reconstruction accept each of `ToN`, `BoT`, `Edge`, `UNSW` and `CSE`. The examples below illustrate different entry points; the package bundles a trained checkpoint only for BoT.

```bash
python preprocessing/build_features.py Edge
python preprocessing/build_splits.py ToN
python preprocessing/ton_csv.py --workers 4 --output ./outputs/tgid-ton-rebuilt.csv
python preprocessing/assemble_pt.py UNSW --output ./outputs/tgid-unsw-rebuilt
```

Using the `netFound` Python environment for packet-level extraction and encoding:

```bash
python preprocessing/capture_embeddings.py BoT \
  Scan__Service__IoT_Dataset_ServiceScan__00008_20180515135407.pcap --output ./outputs/tgid-bot-capture
python preprocessing/ton_capture.py normal_DoS_1 \
  --annotation-cache ./outputs/tgid-ton-annotations --output ./outputs/tgid-ton-windows
python preprocessing/ton_embeddings.py 000000_b2_l13.arrow \
  --output ./outputs/tgid-ton-window-vectors.npz
```
