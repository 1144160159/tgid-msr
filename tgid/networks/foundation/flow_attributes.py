import numpy as np
import pandas as pd

CATEGORICAL_FIELDS = (
    "protocol",
    "source_port",
    "destination_port",
    "source_node",
    "destination_node",
    "protocol_destination_port",
    "source_destination_nodes",
    "source_destination_ports",
)


def integer_category(values, maximum=None):
    values = np.asarray(values, dtype=np.float64)
    good = np.isfinite(values) & (values >= 0)
    if maximum is not None:
        good &= values <= maximum
    good &= np.where(np.isfinite(values), values, 0) == np.floor(
        np.where(np.isfinite(values), values, 0)
    )
    result = np.full(len(values), "missing", dtype=object)
    result[good] = np.asarray(values[good], dtype=np.int64).astype(str)
    return result


def feature_frame(
    numeric, source_node, destination_node, source_port, destination_port, protocol
):
    numeric = np.asarray(numeric, dtype=np.float32)
    if numeric.ndim != 2 or not np.isfinite(numeric).all():
        raise ValueError("Invalid numeric signal")
    if any(
        (
            len(a) != len(numeric)
            for a in (
                source_node,
                destination_node,
                source_port,
                destination_port,
                protocol,
            )
        )
    ):
        raise ValueError("Transport row alignment differs")
    frame = pd.DataFrame(
        numeric,
        columns=[f"numeric_{i:03d}" for i in range(numeric.shape[1])],
        copy=False,
    )
    fields = dict(
        protocol=integer_category(protocol, 255),
        source_port=integer_category(source_port, 65535),
        destination_port=integer_category(destination_port, 65535),
        source_node=integer_category(source_node),
        destination_node=integer_category(destination_node),
    )
    fields["protocol_destination_port"] = (
        fields["protocol"] + "|" + fields["destination_port"]
    )
    fields["source_destination_nodes"] = (
        fields["source_node"] + "|" + fields["destination_node"]
    )
    fields["source_destination_ports"] = (
        fields["source_port"] + "|" + fields["destination_port"]
    )
    for name in CATEGORICAL_FIELDS:
        frame[name] = fields[name]
    return frame
