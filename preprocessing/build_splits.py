"""Build the detector's labels, node vocabulary and splits from local row signal."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
POOLS = ('train','validation','test')


def ton_groups(groups, labels):
    _, inverse = np.unique(groups,return_inverse=True)
    hist = np.bincount(inverse*10+labels,minlength=(int(inverse.max())+1)*10).reshape(-1,10)
    total = hist.sum(0)
    target = np.asarray([.7,.15,.15])[:,None]*total
    rng = np.random.default_rng(42)
    order = rng.permutation(len(hist))
    importance = (hist/total).max(1)
    order = order[np.argsort(-importance[order],kind='stable')]
    assigned = np.zeros((3,10),np.int64)
    choice = np.empty(len(hist),dtype=np.int8)
    for j in order:
        c = hist[j]
        delta = ((2*(assigned-target)*c+c*c)/(target*total)).sum(1)
        pool = int(np.argmin(delta))
        choice[j] = pool
        assigned[pool] += c
    return {name+'_ordered':rng.permutation(np.flatnonzero(choice[inverse]==i)) for i,name in enumerate(POOLS)}


def build(ds, output):
    folder=DATA/ds
    pt=torch.load(folder/'flows.pt',map_location='cpu',weights_only=False,mmap=True)
    rows=pt.row_id.numpy()
    nodes,inverse=np.unique(np.r_[pt.src.numpy(),pt.dst.numpy()],return_inverse=True)
    src,dst=np.split(inverse,2)
    ts=pt.t.numpy().astype(np.int64)
    arrays=dict(row_ids=rows,src=src,dst=dst,timestamp=ts,node_original_ids=nodes)
    if ds=='ToN':
        y=pt.attack.numpy().astype(np.int64)
        arrays.update(attack=y,binary=pt.label.numpy(),**ton_groups(pt.split_group_id.numpy(),y))
    else:
        reg=json.loads((DATA/'labels/dids_mfl_fig6_class_families.json').read_text())['datasets'][ds]
        with np.load(folder/'flow_sources/unified_labels.npz') as label, np.load(folder/'flow_sources/membership.npz') as member:
            for z in [label,member]:
                np.testing.assert_array_equal(z['row_ids'],rows)
            original=label['effective_original_attack']
            family=np.full(original.shape,-1,dtype=np.int64)
            for i, entry in enumerate(reg):
                family[np.isin(original,entry['original_classes'])]=i
            np.testing.assert_array_equal(family>=0,label['included'])
            arrays.update(binary=label['label'],attack=family,fine_attack=label['attack'],
                          original_attack=label['original_attack'],effective_original_attack=original)
            order=np.argsort(rows,kind='stable')
            for p in POOLS:
                ids=member[p+'_row_ids']
                idx=order[np.searchsorted(rows[order],ids)]
                np.testing.assert_array_equal(rows[idx],ids)
                valid,missing=idx[ts[idx]>=0],idx[ts[idx]<0]
                arrays[p+'_known']=valid[np.lexsort((rows[valid],ts[valid]))]
                arrays[p+'_missing']=missing[np.argsort(rows[missing],kind='stable')]
                arrays[p+'_ordered']=idx
    with np.load(folder/'inputs.npz') as expected:
        if set(arrays)!=set(expected.files):
            raise ValueError('Split fields differ')
        for k,v in arrays.items():
            np.testing.assert_array_equal(v,expected[k],err_msg=k)
    if output:
        with output.open('xb') as f:
            np.savez(f,**arrays)
    record=dict(dataset=ds,pt_rows=len(rows),arrays_verified=len(arrays),ordered_membership_equal=True,
                included_rows=sum(len(arrays[k+'_ordered']) for k in POOLS))
    (ROOT/'reports'/('split_'+ds+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['BoT','CSE','ToN','UNSW','Edge'])
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    build(a.dataset,a.output)
