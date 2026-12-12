"""Parse capture records, split bidirectional flows and sample the Edge ICMP capture."""
import hashlib
import ipaddress
import struct
from collections import OrderedDict
from pathlib import Path


def pcap_endian_and_resolution(magic: bytes) -> tuple[str, int]:
    table = {
        b"\xd4\xc3\xb2\xa1": ("<", 1_000),
        b"\xa1\xb2\xc3\xd4": (">", 1_000),
        b"\x4d\x3c\xb2\xa1": ("<", 1),
        b"\xa1\xb2\x3c\x4d": (">", 1),
    }
    if magic not in table:
        raise ValueError(f"Unsupported PCAP magic: {magic.hex()}")
    return table[magic]


def pcap_linktype(global_header: bytes) -> int:
    if len(global_header) < 24:
        raise ValueError("Truncated PCAP global header")
    endian, _ = pcap_endian_and_resolution(global_header[:4])
    return struct.unpack(endian + "I", global_header[20:24])[0]


def parse_network_tuple(packet: bytes, linktype: int = 1) -> tuple[str, int, str, int, int, int] | None:
    """Parse IP endpoints from Ethernet, Linux cooked, loopback or raw PCAP."""
    if linktype == 1:  # DLT_EN10MB / Ethernet
        if len(packet) < 14:
            return None
        ethertype = struct.unpack("!H", packet[12:14])[0]
        offset = 14
        while ethertype in (0x8100, 0x88A8) and len(packet) >= offset + 4:
            ethertype = struct.unpack("!H", packet[offset + 2:offset + 4])[0]
            offset += 4
    elif linktype == 113:  # DLT_LINUX_SLL
        if len(packet) < 16:
            return None
        ethertype = struct.unpack("!H", packet[14:16])[0]
        offset = 16
    elif linktype == 276:  # DLT_LINUX_SLL2
        if len(packet) < 20:
            return None
        ethertype = struct.unpack("!H", packet[0:2])[0]
        offset = 20
    elif linktype in (101, 12, 228, 229):  # RAW, legacy RAW, IPv4, IPv6
        if not packet:
            return None
        offset = 0
        version = packet[0] >> 4
        ethertype = 0x0800 if version == 4 else 0x86DD if version == 6 else 0
    elif linktype in (0, 108):  # NULL / LOOP, four-byte address family
        if len(packet) < 5:
            return None
        offset = 4
        version = packet[offset] >> 4
        ethertype = 0x0800 if version == 4 else 0x86DD if version == 6 else 0
    else:
        return None

    if ethertype == 0x0800 and len(packet) >= offset + 20:
        ihl = (packet[offset] & 0x0F) * 4
        protocol = packet[offset + 9]
        src_ip = str(ipaddress.IPv4Address(packet[offset + 12:offset + 16]))
        dst_ip = str(ipaddress.IPv4Address(packet[offset + 16:offset + 20]))
        l4 = offset + ihl
        version = 4
    elif ethertype == 0x86DD and len(packet) >= offset + 40:
        protocol = packet[offset + 6]
        src_ip = str(ipaddress.IPv6Address(packet[offset + 8:offset + 24]))
        dst_ip = str(ipaddress.IPv6Address(packet[offset + 24:offset + 40]))
        l4 = offset + 40
        version = 6
    else:
        return None

    if protocol in (6, 17) and len(packet) >= l4 + 4:
        src_port, dst_port = struct.unpack("!HH", packet[l4:l4 + 4])
    else:
        src_port = dst_port = 0
    return src_ip, src_port, dst_ip, dst_port, protocol, version


def _pcap_records(path: Path):
    """Yield (global_header, record_header, packet) without decoding payloads."""
    with path.open("rb") as handle:
        global_header = handle.read(24)
        if len(global_header) != 24:
            raise ValueError(f"Truncated global header: {path}")
        endian, _ = pcap_endian_and_resolution(global_header[:4])
        while True:
            record_header = handle.read(16)
            if not record_header:
                break
            if len(record_header) != 16:
                raise ValueError(f"Truncated record header: {path}")
            _, _, incl_len, _ = struct.unpack(endian + "IIII", record_header)
            packet = handle.read(incl_len)
            if len(packet) != incl_len:
                raise ValueError(f"Truncated packet: {path}")
            yield global_header, record_header, packet


def filter_classic_pcap_supported(raw_path: Path, filtered_path: Path) -> dict:
    """Safe streaming fallback when PcapPlusPlus crashes on malformed packets."""
    read_packets = written_packets = 0
    output = None
    try:
        for global_header, record_header, packet in _pcap_records(raw_path):
            read_packets += 1
            flow_tuple = parse_network_tuple(packet, pcap_linktype(global_header))
            if flow_tuple is None or flow_tuple[4] not in (1, 6, 17, 58):
                continue
            if output is None:
                output = filtered_path.open("wb")
                output.write(global_header)
            output.write(record_header)
            output.write(packet)
            written_packets += 1
    finally:
        if output is not None:
            output.close()
    if not written_packets:
        raise RuntimeError(f"Fallback filter produced no supported packets: {raw_path}")
    return {"packets_read": read_packets, "packets_written": written_packets,
            "filter": "python_streaming_fallback_v1"}


def split_pcap_by_connection(filtered_path: Path, split_dir: Path,
                             max_open_files: int = 512) -> dict:
    """Split a classic PCAP into complete bidirectional IP flows.

    PcapSplitter may stop at an output append error while still returning zero.
    This implementation writes every input record exactly once and refuses to
    complete unless the input and output packet counters match.
    """
    handles: OrderedDict[str, object] = OrderedDict()
    created: set[str] = set()
    read_packets = written_packets = unsupported_packets = 0
    linktype = None
    try:
        for global_header, record_header, packet in _pcap_records(filtered_path):
            read_packets += 1
            current_linktype = pcap_linktype(global_header)
            if linktype is None:
                linktype = current_linktype
            elif current_linktype != linktype:
                raise RuntimeError(
                    f"Multiple link types in classic PCAP {filtered_path}: "
                    f"{linktype} and {current_linktype}")
            flow_tuple = parse_network_tuple(packet, current_linktype)
            if flow_tuple is None:
                unsupported_packets += 1
                continue
            src_ip, src_port, dst_ip, dst_port, protocol, _ = flow_tuple
            endpoint_a, endpoint_b = sorted(((src_ip, src_port), (dst_ip, dst_port)))
            identity = (
                f"{protocol}|{endpoint_a[0]}|{endpoint_a[1]}|"
                f"{endpoint_b[0]}|{endpoint_b[1]}"
            )
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            path = split_dir / f"flow-{protocol}-{digest}.pcap"

            handle = handles.pop(digest, None)
            if handle is None:
                if len(handles) >= max_open_files:
                    _, oldest = handles.popitem(last=False)
                    oldest.close()
                if digest in created:
                    handle = path.open("ab")
                else:
                    handle = path.open("wb")
                    handle.write(global_header)
                    created.add(digest)
            handles[digest] = handle
            handle.write(record_header)
            handle.write(packet)
            written_packets += 1
    finally:
        for handle in handles.values():
            handle.close()

    if read_packets == 0:
        raise RuntimeError(f"No packets in filtered capture: {filtered_path}")
    if unsupported_packets or written_packets != read_packets:
        raise RuntimeError(
            f"Incomplete connection split for {filtered_path}: read={read_packets}, "
            f"written={written_packets}, unsupported={unsupported_packets}")
    return {
        "packets_read": read_packets,
        "packets_written": written_packets,
        "flows": len(created),
        "linktype": linktype,
        "splitter": "python_bidirectional_five_tuple_v1",
    }


def sample_icmp_flows(split_dir: Path, limit: int = 10_000) -> dict:
    """Turn the source-spoofed ICMP flood into a bounded, auditable flow sample.

    PcapSplitter's connection mode puts all non-TCP/UDP packets into one file.
    netFound then rejects it because that pseudo-flow contains millions of
    endpoints.  A single ICMP request is a valid one-packet flow, so select
    10,000 packets at deterministic, evenly spaced positions across the PCAP.
    This is the upstream tokenizer's documented default class-size bound.
    """
    aggregate_files: list[Path] = []
    total_icmp_packets = 0
    for path in sorted(p for p in split_dir.iterdir() if p.is_file()):
        protocols = set()
        packets = 0
        for global_header, _, packet in _pcap_records(path):
            flow_tuple = parse_network_tuple(packet, pcap_linktype(global_header))
            if flow_tuple is not None:
                protocols.add(flow_tuple[4])
                packets += flow_tuple[4] == 1
        if protocols == {1} and packets:
            aggregate_files.append(path)
            total_icmp_packets += packets

    if not aggregate_files or total_icmp_packets == 0:
        raise RuntimeError("No aggregate ICMP flow found for DDoS_ICMP")

    sample_count = min(limit, total_icmp_packets)
    targets = {
        ((2 * index + 1) * total_icmp_packets) // (2 * sample_count)
        for index in range(sample_count)
    }
    if len(targets) != sample_count:
        raise RuntimeError("ICMP systematic sample produced duplicate indices")

    for stale in split_dir.glob("icmp-sampled-*.pcap"):
        stale.unlink()
    selected = 0
    icmp_index = 0
    selected_start_ns = None
    selected_end_ns = None
    for source in aggregate_files:
        for global_header, record_header, packet in _pcap_records(source):
            flow_tuple = parse_network_tuple(packet, pcap_linktype(global_header))
            if flow_tuple is None or flow_tuple[4] != 1:
                continue
            if icmp_index in targets:
                output = split_dir / f"icmp-sampled-{selected:05d}.pcap"
                with output.open("wb") as handle:
                    handle.write(global_header)
                    handle.write(record_header)
                    handle.write(packet)
                endian, fraction_to_ns = pcap_endian_and_resolution(global_header[:4])
                ts_sec, ts_frac, _, _ = struct.unpack(endian + "IIII", record_header)
                timestamp_ns = ts_sec * 1_000_000_000 + ts_frac * fraction_to_ns
                selected_start_ns = timestamp_ns if selected_start_ns is None else min(selected_start_ns, timestamp_ns)
                selected_end_ns = timestamp_ns if selected_end_ns is None else max(selected_end_ns, timestamp_ns)
                selected += 1
            icmp_index += 1

    if selected != sample_count:
        raise RuntimeError(f"Expected {sample_count} sampled ICMP flows, wrote {selected}")
    for source in aggregate_files:
        source.unlink()

    return {
        "policy": "systematic_time_order_sample_of_one_packet_icmp_flows",
        "reason": "PcapSplitter connection mode aggregates source-spoofed ICMP endpoints",
        "source_aggregate_files": [str(path) for path in aggregate_files],
        "total_icmp_packets": total_icmp_packets,
        "sample_limit": limit,
        "sampled_flows": selected,
        "sampling_fraction": selected / total_icmp_packets,
        "selected_start_time_ns": selected_start_ns,
        "selected_end_time_ns": selected_end_ns,
    }
