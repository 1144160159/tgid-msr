# TGID-MSR

Official implementation of **Beyond Binary Alerts: Resolving Bidirectional Class Confusion in Network Intrusion Detection via Margin-Guarded Updates and Spectral Rectification**.

## Repository Structure

- `tgid/`: Core algorithmic and runtime implementation (Eqs. 4–9 and Proposition 1).
- `preprocessing/`: Packet encoding (`netFound`), row alignment, feature reconstruction, and split reconstruction for all five benchmarks.
- `configs/`: Feature schemas (`datasets.json`), attack-family mappings (`families.json`), runtime settings (`release.json`, `statistical_reference.json`), and tested package versions (`tested_environment.json`).
- `checkpoints/BoT/best.pth`: Trained BoT five-shot checkpoint.
- `reproducibility/`:
  - `supervised_pair_weights.csv` and `five_shot_weights.csv`: full five-benchmark supervised $(\eta, \tau)$ and five-shot $(\lambda, \alpha, \beta, r, \gamma)$ parameter tables reported in Section 4.
  - `dataset_sizes.csv` and `split_class_counts.csv`: partition sizes and per-class counts across all five benchmarks.
  - `reproduce_tables.py` scores BoT predictions using the same external episodes as `replay.py`.
  - [`DATA_PIPELINE.md`](reproducibility/DATA_PIPELINE.md) and [`IMPLEMENTATION.md`](reproducibility/IMPLEMENTATION.md): preprocessing and module documentation.
- `tests/`: Synthetic unit tests for the mathematical core.
- `replay.py`: Standalone five-shot checkpoint inference script.

## Benchmarks

| Dataset ID | Benchmark | Statistical Features |
|---|---|---:|
| ToN | CIC-ToN-IoT | 76 |
| BoT | CIC-BoT-IoT | 76 |
| Edge | Edge-IIoTset | 40 |
| UNSW | NF-UNSW-NB15-v2 | 38 |
| CSE | NF-CSE-CIC-IDS2018-v2 | 38 |

## Quick Verification

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

The tests use synthetic inputs and run on CPU. They cover the reversal bound in Proposition 1, HodgeRank coupling, interval overlap and spectral rectification.

## Prepared Dataset Files

Place the companion `data/` directory next to this code directory. It contains all five datasets' `flows.pt`, independent embeddings, split arrays and numeric/transport/host sidecars. BoT, Edge, UNSW and CSE use `embeddings.npy`. ToN uses lossless `embeddings.npz` with key `embeddings`. Shapes, precision, row correspondence and SHA-256 fingerprints are recorded in `../data/manifest.json`.

For this layout, use `--assets ..`. Obtain the official TabICLv2 checkpoint separately and place it at `../data/pretrained/tabicl-v2.ckpt` before running BoT inference. Other datasets' trained model checkpoints are not bundled.

## Running Checkpoint Inference

Install the CUDA-matched dependencies in `requirements.txt` (tested environment recorded in `configs/tested_environment.json`). Point `--assets` to the parent directory of `data/`. Supply your own [episode manifest](reproducibility/DATA_PIPELINE.md#bot-evaluation-assets--episodes) with `--episodes` and use the same file for inference and scoring.

```bash
python3 replay.py --assets /path/to/assets --episodes /path/to/episodes.npz --output bot_replay --check-only
python3 replay.py --assets /path/to/assets --episodes /path/to/episodes.npz --output bot_replay
python3 reproducibility/reproduce_tables.py --assets /path/to/assets --episodes /path/to/episodes.npz \
  --predictions bot_replay/BoT-predictions.npz --output outputs/bot_metrics
```

By default, `replay.py` runs ten episodes with the bundled `checkpoints/BoT/best.pth`. Use `--draws 1` to run just the first episode. The output file `bot_replay/BoT-predictions.npz` contains query row IDs, class probabilities and predictions.

## Documentation & License

- [Data and preprocessing pipeline](reproducibility/DATA_PIPELINE.md)
- [Implementation overview](reproducibility/IMPLEMENTATION.md)
- [Preprocessing scripts](preprocessing/README.md)
- [Third-party notices](tgid/networks/THIRD_PARTY_NOTICES.md)

Raw packet captures, raw CSVs, reconstruction ledgers and pretrained `netFound-base` / `TabICLv2` weights are obtained separately. TGID-MSR uses the [MIT License](LICENSE). Third-party components retain their upstream licenses.
