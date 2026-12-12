"""Rebuild the ToN flow CSV from the preserved records and the physical CIC window catalog."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    import sys
    sys.path.insert(0, str(ROOT))
from tgid.flows import input_fields
LINEAGE = ROOT / 'data/ToN/flow_sources'
ATTACKS = ('Benign', 'backdoor', 'ddos', 'dos', 'injection', 'mitm', 'password', 'ransomware', 'scanning', 'xss')
DISPLAY_ZONE = timezone(timedelta(hours=10))


def group_number(identity):
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'little') & ((1 << 63) - 1)


def preserved_rows(path, columns, fields):
    tensors = torch.load(LINEAGE / 'preserved/other_eight_original_tensors.pt', map_location='cpu',
                         weights_only=False, mmap=True)
    with (LINEAGE / 'preserved/other_eight_original_rows.csv').open(newline='') as source, path.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(csv.DictReader(source)):
            source_row = int(row.pop('original_pt_row'))
            csv_row = int(row.pop('original_csv_row'))
            content = json.dumps([row[k] for k in fields if k not in ('Label', 'Attack')], separators=(',', ':'))
            endpoints = sorted(((row['Src IP'], int(row['Src Port'])), (row['Dst IP'], int(row['Dst Port']))))
            (a, ap), (b, bp) = endpoints
            pair = f"{int(row['Protocol'])}|{a}|{ap}|{b}|{bp}"
            row.update(row_id=index, record_origin='preserved_other_eight', original_pt_row=source_row,
                       original_csv_row=csv_row, original_embedding_row=int(tensors['embedding_row'][index]),
                       embedding_archive_row=-1, embedding_row=index, source_capture='',
                       start_time_ns=int(tensors['real_start_time_ns'][index]), end_time_ns=int(tensors['real_end_time_ns'][index]),
                       real_time_valid=int(tensors['real_time_valid'][index]), embedding_valid=int(tensors['alignment_valid'][index]),
                       physical_group_id=group_number('legacy_csv:' + content), packet_sha256='', flow_digest='',
                       bro_connections=0, ground_truth_file='', ground_truth_line=-1, annotation_status=input_fields()["retained_label_status"],
                       arrow_row=-1, cic_window_id=-1, window_end_reason='unchanged', split_group_id=group_number(pair),
                       parent_flow_group_id=-1, embedding_unique_id=-1)
            writer.writerow(row)


def window_rows(job):
    capture, path, columns, fields, retained = job
    archive = np.load(LINEAGE / 'new_embeddings/global_rows.npy', mmap_mode='r')
    windows = pq.ParquetFile(LINEAGE / 'catalog' / (capture + '.parquet'))
    with path.open('x', newline='', buffering=8 << 20) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        for batch in windows.iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                pos = int(row['new_position'])
                index = retained + pos
                time = datetime.fromtimestamp(int(row['start_time_ns']) / 1e9, DISPLAY_ZONE)
                values = {k: row[k] for k in fields}
                values.update({'Flow ID': f"{row['src_ip']}-{row['dst_ip']}-{int(row['src_port'])}-{int(row['dst_port'])}-{int(row['Protocol'])}",
                               'Src IP': row['src_ip'], 'Src Port': int(row['src_port']), 'Dst IP': row['dst_ip'],
                               'Dst Port': int(row['dst_port']), 'Timestamp': time.strftime('%d/%m/%Y %I:%M:%S %p').lower(),
                               'Label': 1, 'Attack': ATTACKS[int(row['attack'])]})
                values.update(row_id=index, record_origin='rebuilt_DoS_DDoS', original_pt_row=-1, original_csv_row=-1,
                              original_embedding_row=-1, embedding_archive_row=int(archive[pos]), embedding_row=index,
                              source_capture=row['source_capture'], start_time_ns=int(row['start_time_ns']),
                              end_time_ns=int(row['end_time_ns']), real_time_valid=1, embedding_valid=1,
                              physical_group_id=group_number('raw_packet:' + row['flow_identity'] + ':' + row['packet_sha256']),
                              packet_sha256=row['packet_sha256'], flow_digest=row['flow_digest'], bro_connections=-1,
                              ground_truth_file=f"GroundTruth_Network_{int(row['gt_file'])}.csv",
                              ground_truth_line=int(row['gt_line']),
                              annotation_status='every_packet_covered_by_time_matched_unique_target_GT;official_window_tokens_verified',
                              arrow_row=int(row['arrow_row']), cic_window_id=int(row['window_id']), window_end_reason=row['end_reason'],
                              split_group_id=group_number(row['flow_identity']),
                              parent_flow_group_id=group_number(capture + ':' + row['flow_identity']),
                              embedding_unique_id=int(row['unique_embedding_id']))
                writer.writerow(values)
    return path


def build(destination, workers):
    if destination.exists():
        raise FileExistsError(destination)
    source = json.loads((LINEAGE / 'preserve_complete.json').read_text())
    catalog = json.loads((LINEAGE / 'catalog_complete.json').read_text())
    expected = json.loads((LINEAGE / 'csv_complete.json').read_text())
    columns = expected['columns']
    with (LINEAGE / 'normalization.pkl').open('rb') as stream:
        numeric = pickle.load(stream)['numeric']
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        scratch = Path(directory)
        complete = scratch / 'flows.csv'
        jobs = [(r['capture'], scratch / (r['capture'] + '.csv'), columns, numeric, source['retained'])
                for r in catalog['captures']]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(window_rows, jobs))
        preserved_rows(complete, columns, source['csv_header'])
        with complete.open('ab') as stream:
            for part in parts:
                with part.open('rb') as source_stream:
                    shutil.copyfileobj(source_stream, stream, 8 << 20)
        digest = hashlib.sha256()
        with complete.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != expected['sha256']:
            raise ValueError('Reconstructed CSV differs from the published flow table')
        os.link(complete, destination)
    result = dict(dataset='ToN', rows=expected['rows'], sha256=digest.hexdigest(), byte_identical=True)
    (ROOT / 'reports/csv_rebuild_ToN.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new flow CSV')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    build(args.output.resolve(), args.workers)
