# netFound source subset

This directory retains netFound code from the Systems & Networking Lab at UC Santa Barbara for TGID-MSR packet encoding. The upstream license is preserved in [LICENSE](LICENSE).

- `pre_process_src/`: packet filtering, protocol-header extraction and burst tokenization.
- `src/`: tokenizer, model configuration and frozen encoder inference.
- `configs/DefaultConfigNoTCPOptions.json`: packet-field configuration.
- `requirements.txt`: separate packet-encoding environment; use the root requirements for TGID-MSR checkpoint inference.

Use the release's [preprocessing entry points](../../README.md) and [C++ build instructions](pre_process_src/packets_processing_src/README.md). Upstream Docker, pretraining and fine-tuning workflows are not included in this source subset.

The frozen encoder weights are obtained separately from [netFound-base](https://huggingface.co/snlucsb/netFound-base). Model background: [netFound paper](https://arxiv.org/abs/2310.17025).
