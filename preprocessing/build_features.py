"""Regenerate the CSV numeric, transport and host views and compare every row to release."""
import argparse
import csv
import ipaddress
import json
import os
import sys
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / 'data'


def numeric_view(values, fallback, meta):
    finite = np.isfinite(values)
    safe = np.where(finite, values, 0.)
    measured = np.where(finite, np.sign(safe) * np.log1p(np.abs(safe)), fallback)
    ok = np.isfinite(meta) & (meta >= 0)
    ok[:, 1:] &= meta[:, 1:] <= 65535
    return np.column_stack((measured, finite, np.log1p(np.where(ok, meta, 0.)), ok)).astype(np.float32)


def historical_views(data, files, info, out):
    names, metadata = info['statistics'], info['auxiliary_fields']
    rows = data.row_id.numpy()
    offsets = data.stat_row.numpy()
    if np.any(offsets < 0):
        raise ValueError('Unmapped CSV rows')
    order = np.argsort(offsets, kind='stable')
    sorted_offsets = offsets[order]
    n = len(rows)
    old = data.msg.numpy()
    with files['csv'].open(newline='') as f:
        header = next(csv.reader(f))
    ips = [next(c for c in options if c in header) for options in
           [('Src IP','IPV4_SRC_ADDR','ip.src_host'), ('Dst IP','IPV4_DST_ADDR','ip.dst_host')]]
    use = list(dict.fromkeys(names + [field for field in metadata if field] + ips))
    features = np.empty((n, 2*len(names) + 6), dtype=np.float32)
    raw = np.full((n,len(names)+3), np.nan, dtype=np.float64)
    # Intern host spellings; canonical IDs are assigned in sorted IP-string order afterwards.
    words, vocab = {}, []
    src = np.empty(n, dtype=np.int64)
    dst = np.empty_like(src)
    seen = np.zeros(n, dtype=bool)
    start = 0
    for frame in pd.read_csv(files['csv'], usecols=use, dtype={s:str for s in ips},
                             chunksize=200000, low_memory=False):
        stop = start + len(frame)
        lo, hi = np.searchsorted(sorted_offsets, [start,stop])
        take = order[lo:hi]
        if len(take):
            subset = frame.iloc[offsets[take]-start]
            v = subset[names].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
            meta = np.full((len(v),3),np.nan)
            for j,field in enumerate(metadata):
                if field:
                    values = pd.to_numeric(subset[field], errors='coerce').to_numpy(dtype=np.float64)
                    if j == 0:
                        values = values / (1e6 if field == 'Flow Duration' else 1000.)
                    valid = np.isfinite(values) & (values >= 0)
                    if j:
                        valid &= values <= 65535
                    meta[:,j] = np.where(valid, values, np.nan)
            features[take] = numeric_view(v, old[take], meta)
            raw[take] = np.column_stack((v, meta))
            for column, buffer in zip(ips,[src,dst]):
                spelling, inv = np.unique(subset[column].fillna('').str.strip().to_numpy(),return_inverse=True)
                for value in spelling:
                    if value not in words:
                        words[value] = len(vocab)
                        try:
                            vocab.append(str(ipaddress.ip_address(value)))
                        except ValueError:
                            vocab.append('')
                buffer[take] = np.array([words[s] for s in spelling])[inv]
            seen[take] = True
        start = stop
        if seen.all():
            break
    if not seen.all():
        raise ValueError('CSV ended before all registered rows')
    hosts = np.unique([v for v in vocab if v])
    host_index = {v:i for i,v in enumerate(hosts)}
    lookup = np.array([host_index.get(v,-1) for v in vocab])
    np.savez_compressed(out/'numeric.npz', features=features,row_ids=rows)
    np.savez_compressed(out/'transport.npz', numeric=raw,row_ids=rows)
    np.savez_compressed(out/'hosts.npz', source_host=lookup[src],destination_host=lookup[dst],
                        host_vocabulary=hosts,source_csv_rows=offsets,row_ids=rows)


def ton_views(data, files, info, out):
    import pyarrow as pa
    import pyarrow.csv as arrow
    names, metadata = info['statistics'], info['auxiliary_fields']
    columns = list(dict.fromkeys(names + metadata))
    reader = arrow.open_csv(files['csv'], read_options=arrow.ReadOptions(block_size=32<<20,use_threads=False),
        convert_options=arrow.ConvertOptions(include_columns=columns+['row_id'],
            column_types={**{k:pa.float64() for k in columns},'row_id':pa.int64()},strings_can_be_null=True,
            null_values=['','NaN','nan','Infinity','inf','-Infinity','-inf']))
    n = len(data.row_id)
    numeric = np.lib.format.open_memmap(out/'numeric.npy','w+',dtype=np.float32,shape=(n,2*len(names)+6))
    transport = np.lib.format.open_memmap(out/'transport.npy','w+',dtype=np.float64,shape=(n,3))
    start = 0
    for batch in reader:
        end = start + len(batch)
        np.testing.assert_array_equal(batch['row_id'].to_numpy(), data.row_id[start:end].numpy())
        raw = np.column_stack([batch[name].to_numpy(zero_copy_only=False) for name in names])
        meta = np.column_stack([batch[name].to_numpy(zero_copy_only=False) for name in metadata])
        meta[:,0] /= 1e6
        numeric[start:end] = numeric_view(raw, data.msg[start:end].numpy(), meta)
        transport[start:end] = np.column_stack((raw[:,names.index('Protocol')],meta[:,1:]))
        start = end
    if start != n:
        raise ValueError('ToN row coverage differs')
    numeric.flush()
    transport.flush()
    endpoints = np.load(files['endpoints'], mmap_mode='r')
    src, dst = [endpoints[idx.numpy()-1].astype(np.uint64) >> 16 for idx in [data.src,data.dst]]
    hosts, inv = np.unique(np.concatenate((src,dst)),return_inverse=True)
    np.savez(out/'hosts.npz', source_host=inv[:n], destination_host=inv[n:], host_ipv4=hosts)


def compare_views(files, out):
    for key in ('numeric','transport','hosts'):
        reference = files[key]
        rebuilt = out/reference.name
        if reference.suffix == '.npz':
            with np.load(reference) as a, np.load(rebuilt) as b:
                if set(a.files) != set(b.files):
                    raise ValueError('Different columns in '+key)
                for name in a.files:
                    compare_arrays(a[name],b[name])
        else:
            compare_arrays(np.load(reference,mmap_mode='r'), np.load(rebuilt,mmap_mode='r'))


def compare_arrays(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f'Different array schema: {a.shape} {a.dtype}, {b.shape} {b.dtype}')
    for i in range(0,len(a),20000):
        np.testing.assert_array_equal(a[i:i+20000], b[i:i+20000])


def main(ds, destination):
    info = json.loads((DATA/'datasets.json').read_text())[ds]
    files = {k:DATA/v for k,v in info['files'].items()}
    data = torch.load(files['pt'], map_location='cpu', mmap=True, weights_only=False)
    with tempfile.TemporaryDirectory(dir=destination.parent if destination else None) as tmp:
        out = Path(tmp)
        (ton_views if ds=='ToN' else historical_views)(data, files, info, out)
        compare_views(files,out)
        if destination:
            if destination.exists():
                raise FileExistsError(destination)
            os.rename(out, destination)
    result = dict(dataset=ds, rows=len(data.row_id), csv_statistics=data.msg.shape[1],
                  numeric_width=2*data.msg.shape[1]+6, compared=['numeric','transport','hosts'],
                  all_rows_and_fields_equal=True)
    dest = ROOT/'reports'/('features_'+ds+'.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=['BoT','CSE','Edge','ToN','UNSW'])
    p.add_argument('--output', type=Path, help='Optional new directory for verified regenerated views')
    args = p.parse_args()
    main(args.dataset, args.output)
