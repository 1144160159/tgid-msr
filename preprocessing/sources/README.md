# Low-Level Preprocessing Sources

Recommended reading order from raw packet captures to model inputs:

| Step | Source | Output |
| --- | --- | --- |
| 1. PCAP flow splitting | `split_pcap_by_connection` in [packet_flows.py](packet_flows.py) | Per-connection flow files grouped by protocol and bidirectional endpoints, with input/output packet count checks. |
| 2. Flow encoding | [capture_embeddings.py](../capture_embeddings.py) calling [netFound](netFound/) | Header tokenization and 768-D flow embeddings from the frozen `netFound` encoder. |
| 3. Statistical row alignment | `aligned_flows` in [row_alignment.py](../row_alignment.py) | Pairs registered statistical vectors, timestamps, validity flags, and embeddings by row ID. |

## ToN DoS/DDoS Time Windows

A single bidirectional connection can span multiple statistical windows. For ToN DoS/DDoS, statistics and header tokens are generated per window under a shared window ID:

1. [annotations.py](ton_cic/annotations.py) matches capture annotations with connection records; [segment.cpp](ton_cic/segment.cpp) segments windows and calls [features.hpp](ton_cic/features.hpp) to compute window statistics.
2. [catalog.py](ton_cic/catalog.py) reads physical windows in capture order to build the window-to-input map and Arrow shards (`catalog.py --captures <captures_parent_dir> --output <new_dir>`).
3. [ton_embeddings.py](../ton_embeddings.py) runs inference on the shards, and [window_vectors.py](ton_cic/window_vectors.py) maps each unique input embedding back to all corresponding physical-window rows.
4. [ton_windows_pt.py](../ton_windows_pt.py) combines these windows with the retained eight-class records into `flows.pt`.

Canonical feature names and schemas for all five datasets are recorded in [datasets.json](../../configs/datasets.json).
