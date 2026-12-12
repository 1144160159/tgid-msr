# Data and Preprocessing Specification

## Dataset Coverage

The five benchmarks are ToN (CIC-ToN-IoT), BoT (CIC-BoT-IoT), Edge (Edge-IIoTset), UNSW (NF-UNSW-NB15-v2), and CSE (NF-CSE-CIC-IDS2018-v2). Feature schemas and class-family mappings are stored in `configs/datasets.json` and `configs/families.json`; partition sizes and per-class counts are recorded in `dataset_sizes.csv` and `split_class_counts.csv`.

Shared preprocessing scripts under `preprocessing/` support all five datasets: `build_features.py` constructs numeric, transport, and host views; `build_splits.py` constructs train/validation/test splits; and `assemble_pt.py` assembles aligned flow tensors. Packet-level encoding uses `capture_embeddings.py` and the bundled `netFound` preprocessing sources (see [preprocessing/README.md](../preprocessing/README.md)).

For BoT, Edge, UNSW, and CSE, `row_alignment.py` joins `flow_sources/parent.pt`, `flow_sources/aligned/row_fields.pt`, and `flow_sources/aligned/netfound.npy`, checking row IDs, timestamps, validity flags, and 768-D embedding width. Split construction uses `flow_sources/unified_labels.npz`, `flow_sources/membership.npz`, and the class-family mapping in `configs/families.json`.

## Prepared Data Delivery

The separate companion `../data/` directory (relative to the code repository root) contains all five aligned flow tensors, exported embeddings and inference sidecars. See the companion `../data/README.md`. For every dataset, exported embedding row i equals `flows.pt.netfound_emb[i]` and its sample identity is `flows.pt.row_id[i]`. Embeddings retain their original precision. ToN uses lossless ZIP compression (`embeddings.npz`, array key `embeddings`). The other four datasets use `.npy`.

The delivered metadata retains references to raw reconstruction assets that are not packaged. `manifest.json` distinguishes included inference files from those external reconstruction files. The standalone dataset package includes no model checkpoints or third-party pretrained weights.

## BoT Evaluation Assets & Episodes

The bundled model is `checkpoints/BoT/best.pth`. Pass the parent of the following files to `replay.py` via `--assets`.

- `data/datasets.json`, `data/input_fields.json`, and `data/BoT/` (`flows.pt`, `inputs.npz`, and numeric/transport/host sidecars)
- `data/pretrained/tabicl-v2.ckpt` (configured in `configs/statistical_reference.json`)

Provide an external NumPy archive via `--episodes` to both `replay.py` and `reproduce_tables.py`. For each episode `i` from 1 through `--draws` (default 10), include three one-dimensional integer arrays.

- `support_ids_i` contains 25 distinct flow row IDs from the BoT test partition.
- `support_labels_i` contains the corresponding episode-local labels 0 through 4, five per class.
- `query_ids_i` contains 75 distinct test row IDs disjoint from the support IDs for that episode.

Replace `i` with the episode number, for example `support_ids_1`. Use the original flow row IDs and preserve query order when scoring.

## Packet Encoding and Row Alignment

The packet preprocessing pipeline starts from original PCAP/PCAPNG captures: packet filtering, bidirectional connection splitting, header extraction, and burst tokenization precede frozen `netFound-base` inference. Tokens encode IPv4 headers plus TCP, UDP, or ICMP fields alongside burst direction, byte counts, packet counts, and inter-arrival times (up to 12 bursts and 6 packets per burst; intermediate payload placeholders are stripped by the no-payload tokenizer), producing 768-dimensional flow embeddings.

For ToN DoS/DDoS, statistics and header tokens share CIC bidirectional capture/window IDs. The window catalog maps 6,174,503 physical windows to 984,634 distinct encoder inputs (deduplicating identical encoder computations while retaining all physical rows); combined with 246,149 records from the other eight classes, ToN totals 6,420,652 rows. Partitions are grouped by canonical bidirectional five-tuple across captures with zero cross-partition group overlap.

`alignment_valid` records verified row-to-embedding alignment and `real_time_valid` records verified timestamps (`-1` when unavailable). Numeric views apply signed `log1p` to finite fields, append finite-value indicators, and fall back to the archived statistical feature for non-finite entries. Within five-shot transfer, support folds and statistics are estimated strictly from the labeled support set, while the final MSR step builds a transductive multi-relation graph over support and unlabeled query features.
