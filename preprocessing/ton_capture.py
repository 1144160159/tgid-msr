"""Reconstruct ToN CIC windows, header tokens and GT signal from a packaged PCAP."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import ctypes.util

import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=HERE/'sources/ton_cic'
DATA=ROOT/'data/ToN'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    receipts=json.loads((DATA/'flow_sources/capture_metadata/capture_receipts.json').read_text())
    parser.add_argument('capture',choices=[r['capture'] for r in receipts])
    parser.add_argument('--output',required=True,type=Path,help='new directory for all accepted windows and tokens')
    parser.add_argument('--annotation-cache',required=True,type=Path,help='generated once from packaged GT and Bro files')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if not (args.annotation_cache/'COMPLETE.json').is_file():
        with tempfile.TemporaryDirectory(dir=args.annotation_cache.parent) as staging:
            subprocess.run([sys.executable,str(SOURCE/'annotations.py'),'--root',str(DATA/'annotations'),
                            '--out',staging],check=True)
            os.rename(staging,args.annotation_cache)
    binary=args.output/'segment'
    libs=[ctypes.util.find_library(x) for x in ('pcap','crypto')]
    if not all(libs):
        raise RuntimeError('libpcap and libcrypto are required')
    subprocess.run(['g++','-O2','-std=c++17',str(SOURCE/'segment.cpp'),*['-l:'+x for x in libs],'-o',str(binary)],check=True)
    idx=json.loads((DATA/'captures.json').read_text())
    raw=next(ROOT/'data'/r['path'] for r in idx if Path(r['source']).stem==args.capture)
    old=next(r for r in receipts if r['capture']==args.capture)
    digest=hashlib.sha256()
    with raw.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            digest.update(block)
    if digest.hexdigest()!=old['raw_sha256']:
        raise ValueError('Raw PCAP digest differs from the window release')
    prefix=args.output/args.capture
    proc=subprocess.run([str(binary),str(raw),str(prefix),str(DATA/'flow_sources/capture_metadata/numeric_header.txt'),
        str(args.annotation_cache/(args.capture+'.intervals.tsv')),'target'])
    if proc.returncode!=old['exit_code']:
        raise ValueError('Capture termination differs from release')
    reference=pq.read_table(DATA/'flow_sources/catalog'/(args.capture+'.parquet'))
    with prefix.with_suffix('.csv').open() as f:
        records=csv.DictReader(f)
        # Check physical identity and time plus every released statistic before normalization.
        limits=(DATA/'flow_sources/capture_metadata/numeric_header.txt').read_text().strip().split(',')
        cols=['window_id','packet_sha256','start_time_ns','end_time_ns',*limits]
        if len(reference)!=old['accepted']:
            raise ValueError('Different accepted-window count')
        offset=0
        for batch in reference.select(cols).to_batches(max_chunksize=65536):
            expected=batch.to_pydict()
            for i in range(len(batch)):
                actual=next(records)
                for k in cols:
                    v=expected[k][i]
                    if (actual[k] if isinstance(v,str) else float(actual[k]) if k in limits else int(actual[k])) != v:
                        raise ValueError(f'Window {offset+i} field {k} differs')
            offset+=len(batch)
        if next(records,None) is not None:
            raise ValueError('Extra physical window')
    report=dict(capture=args.capture,accepted_windows=offset,raw_sha256=digest.hexdigest(),
                checked_statistics=len(limits),all_window_ids_packet_hashes_and_times_equal=True)
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
