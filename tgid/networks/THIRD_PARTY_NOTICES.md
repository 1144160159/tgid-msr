# Third-Party Notices

TGID-MSR builds on the following third-party implementations and pretrained components.

## DIDS-MFL

Parts of the temporal graph backbone follow the DIDS-MFL training lineage (`qcydm/DIDS-MFL`, revision `d9b1c04e1cd4f6ca4a66171376ab63e8855fdccc`), described in Qiu et al., *Disentangled Dynamic Intrusion Detection*, IEEE TPAMI (2025), DOI `10.1109/TPAMI.2025.3595671`. Because no LICENSE file was present in that upstream checkout, this repository does not assign a replacement license to those upstream components.

## TabICL

The evaluation runtime uses TabICL v2.2.0 (commit `d83091b845a8c5f7c087bd54964f755a9e560f45`), distributed under the BSD 3-Clause License. The frozen official weight (`tabicl-v2.ckpt`) is expected under the external assets directory as configured in `../../configs/statistical_reference.json`. Source-package licensing and pretrained checkpoint licensing remain separate under their respective upstream terms.

## Other Dependencies and Input Representations

PyTorch, PyTorch Geometric, `torch-scatter`, NumPy, SciPy, and scikit-learn remain external dependencies under their respective licenses. Tested versions are listed in `../../requirements.txt` and `../../configs/tested_environment.json`.

Preprocessed flow tensors (`flows.pt`) incorporate frozen netFound-base flow embeddings. Data formats and preprocessing interfaces are documented in [the data pipeline specification](../../reproducibility/DATA_PIPELINE.md) and [preprocessing documentation](../../preprocessing/README.md).
