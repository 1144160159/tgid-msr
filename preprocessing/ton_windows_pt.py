"""Rebuild ToN model inputs from the local CIC CSV and window-aligned encoder outputs.
"""
import gc
import hashlib
import ipaddress
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import TemporalData

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    import sys
    sys.path.insert(0, str(ROOT))
from tgid.flows import input_fields
NAMES = ['Benign','backdoor','ddos','dos','injection','mitm','password','ransomware','scanning','xss']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8<<20), b''):
            h.update(block)
    return h.hexdigest()


def build_pt(preserved, meta, old, csv_receipt, dest):
    OUT = ROOT/'data/ToN/flow_sources'
    CSV = ROOT/'data/ToN/flows.csv'
    PT = dest/'flows.pt'
    with (OUT/'normalization.pkl').open('rb') as stream:
        STATS = pickle.load(stream)
    NUMERIC = STATS['numeric']
    import pyarrow as pa
    import pyarrow.csv as pacsv
    nold=preserved['retained'];n=nold+meta['new_rows'];torch.set_num_threads(4)
    # Read the new CSV to construct the PT, rather than independently assembling
    # rows whose relationship to the exported CSV would be implicit.
    arrays={k:np.empty(n,dtype=dtype) for k,dtype in {
        'src_endpoint':np.uint64,'dst_endpoint':np.uint64,'src_layer':np.int64,'dst_layer':np.int64,
        'attack':np.int64,'label':np.int64,'protocol':np.int64,'packet_count':np.int64,
        'start_time_ns':np.int64,'end_time_ns':np.int64,'real_time_valid':bool,'alignment_valid':bool,
        'physical_group_id':np.int64,'original_pt_row':np.int64,'original_csv_row':np.int64,
        'original_embedding_row':np.int64,'embedding_archive_row':np.int64,
        'cic_window_id':np.int64,'split_group_id':np.int64,'parent_flow_group_id':np.int64,'embedding_unique_id':np.int64}.items()}
    msg=np.empty((n,76),dtype=np.float32);duration=np.empty(n,np.float32)
    span=STATS['maxima']-STATS['minima'];cache={};pos=0;raw_finite=True
    def endpoints(frame,prefix):
        ips=frame[prefix+' IP'];ports=frame[prefix+' Port'].to_numpy(np.uint64)
        for s in ips.unique():
            if s not in cache:cache[s]=int(ipaddress.IPv4Address(s))
        return (ips.map(cache).to_numpy(np.uint64)<<np.uint64(16))|ports
    # Stream mixed-type CSV columns in bounded Arrow batches.
    column_types={k:pa.string() for k in csv_receipt['columns']}
    for k in NUMERIC:column_types[k]=pa.float64()
    for k in ['Src Port','Dst Port','Label','row_id','original_pt_row','original_csv_row','original_embedding_row',
              'embedding_archive_row','embedding_row','start_time_ns','end_time_ns','real_time_valid','embedding_valid',
              'physical_group_id','bro_connections','ground_truth_line','arrow_row','cic_window_id','split_group_id','parent_flow_group_id','embedding_unique_id']:column_types[k]=pa.int64()
    local_csv = CSV
    if sha(CSV) != csv_receipt['sha256']:
        raise ValueError('ToN CSV digest differs from the approved window release')
    reader=pacsv.open_csv(local_csv,read_options=pacsv.ReadOptions(block_size=32<<20,use_threads=False),
                         convert_options=pacsv.ConvertOptions(column_types=column_types))
    print(json.dumps({'stage':'pt_read_csv','rows':n}),flush=True)
    for batch in reader:
        f=pa.Table.from_batches([batch]).to_pandas()
        end=pos+len(f);sl=slice(pos,end)
        assert np.array_equal(f.row_id.to_numpy(np.int64),np.arange(pos,end))
        v=f[NUMERIC].apply(pd.to_numeric,errors='coerce').to_numpy(np.float64)
        raw_finite &= bool(np.isfinite(v).all());v=np.nan_to_num(v,nan=0,posinf=0,neginf=0)
        z=np.divide(v-STATS['minima'],span,out=np.zeros_like(v),where=span!=0)
        msg[sl]=z[:,1:];duration[sl]=z[:,0]
        arrays['src_endpoint'][sl]=endpoints(f,'Src');arrays['dst_endpoint'][sl]=endpoints(f,'Dst')
        arrays['src_layer'][sl]=f['Src IP'].str.rsplit('.',n=1).str[-1].isin(['1','255']).to_numpy(np.int64)
        arrays['dst_layer'][sl]=f['Dst IP'].str.rsplit('.',n=1).str[-1].isin(['1','255']).to_numpy(np.int64)
        arrays['attack'][sl]=f.Attack.map({s:i for i,s in enumerate(NAMES)}).to_numpy(np.int64)
        arrays['label'][sl]=f.Label.to_numpy(np.int64);arrays['protocol'][sl]=f.Protocol.to_numpy(np.int64)
        arrays['packet_count'][sl]=(f['Tot Fwd Pkts']+f['Tot Bwd Pkts']).to_numpy(np.int64)
        for k in ['start_time_ns','end_time_ns','real_time_valid','physical_group_id','original_pt_row','original_csv_row','original_embedding_row','embedding_archive_row','cic_window_id','split_group_id','parent_flow_group_id','embedding_unique_id']:
            arrays[k][sl]=f[k].to_numpy(arrays[k].dtype)
        arrays['alignment_valid'][sl]=f.embedding_valid.to_numpy(bool);pos=end
        if pos//250000!=(pos-len(f))//250000:print(json.dumps({'stage':'pt_read_csv','rows_read':pos}),flush=True)
    assert pos==n and np.isfinite(msg).all() and np.isfinite(duration).all()
    del reader;gc.collect()
    for p in [local_csv,CSV]:
        with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    legacy_nodes=np.load(OUT/'ton_nodes.npy')
    all_endpoints=np.unique(np.concatenate((arrays['src_endpoint'],arrays['dst_endpoint'])))
    additional=np.setdiff1d(all_endpoints,legacy_nodes,assume_unique=True)
    def node_ids(v):
        i=np.searchsorted(legacy_nodes,v);inside=i<len(legacy_nodes)
        valid=np.zeros(len(v),bool);valid[inside]=legacy_nodes[i[inside]]==v[inside]
        result=np.empty(len(v),np.int64);result[valid]=i[valid]+1
        result[~valid]=len(legacy_nodes)+np.searchsorted(additional,v[~valid])+1
        return result
    src=node_ids(arrays.pop('src_endpoint'));dst=node_ids(arrays.pop('dst_endpoint'))
    # Preserve every old numeric model input bit-for-bit; fail on any drift.
    for k,v in [('src',src),('dst',dst),('msg',msg),('dt',duration),('attack',arrays['attack']),('label',arrays['label']),('src_layer',arrays['src_layer']),('dst_layer',arrays['dst_layer'])]:
        assert np.array_equal(v[:nold],old[k].numpy()),('retained row drift',k)
    net=np.load(OUT/'new_embeddings/embeddings.npy',mmap_mode='r')
    embedding=torch.empty((n,768),dtype=old['netfound_emb'].dtype)
    embedding[:nold].copy_(old['netfound_emb'])
    for start in range(0,len(net),65536):embedding[nold+start:nold+start+65536].copy_(torch.from_numpy(net[start:start+65536].copy()))
    del net;gc.collect()
    with (OUT/'new_embeddings/embeddings.npy').open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    x=TemporalData(src=torch.from_numpy(src),dst=torch.from_numpy(dst),msg=torch.from_numpy(msg),dt=torch.from_numpy(duration),netfound_emb=embedding)
    for k,v in arrays.items():x[k]=torch.from_numpy(v)
    x.real_start_time_ns=x.start_time_ns.clone();x.real_end_time_ns=x.end_time_ns.clone()
    x.t=torch.where(x.real_time_valid,x.start_time_ns//1000000000,torch.full((n,),-1,dtype=torch.long))
    x.t[:nold]=old['t'];x.binary_label=x.label.clone();x.row_id=torch.arange(n);x.stat_row=x.row_id.clone();x.embedding_row=x.row_id.clone()
    x.original_msg_scale='original ton_statistics.pkl, unchanged; new values may fall outside [0,1], no clipping'
    x.original_row_count=246496;x.original_pt=preserved['source_pt'];x.original_pt_sha256=preserved['source_pt_sha256']
    x.csv_path=str(CSV);x.csv_sha256=csv_receipt['sha256'];x.csv_feature_names=NUMERIC[1:];x.original_attack_names=NAMES
    x.time_unit='unix_seconds';x.timestamp_policy='real_packet_time; unchanged missing flags for eight retained classes; no row-number time'
    x.real_time_second_valid=x.real_time_valid.clone();x.real_start_time_seconds=x.t.clone()
    x.real_end_time_seconds=torch.where(x.real_time_valid,x.end_time_ns//1000000000,torch.full((n,),-1,dtype=torch.long))
    x.time_embedding_alignment_valid=x.real_time_valid & x.alignment_valid
    x.exact_time_embedding_alignment_valid=x.time_embedding_alignment_valid.clone()
    for k in ['time_embedding_alignment_valid','exact_time_embedding_alignment_valid','real_time_second_valid','real_start_time_seconds','real_end_time_seconds']:
        if k in old:x[k][:nold]=old[k]
    time_source = input_fields()['time_source_field']
    x[time_source] = torch.full((n,), 4, dtype=torch.long)
    x[time_source][:nold] = old[time_source]
    x.legacy_t=torch.full((n,),-1,dtype=torch.long);x.legacy_t[:nold]=old['legacy_t']
    x.rebuilt_target_row=torch.zeros(n,dtype=torch.bool);x.rebuilt_target_row[nold:]=True
    x.time_sorted_row_ids=torch.argsort(torch.where(x.real_time_valid,x.t,torch.full((n,),torch.iinfo(torch.int64).max)),stable=True)
    x.full_strict_alignment_ready=False;x.chronology_all_rows_ready=bool(x.real_time_valid.all())
    x.targeted_restoration_ready=True;x.data_version='ToN_DoS_DDoS_CIC_windows_20261113_v2'
    x.provenance_manifest=str(OUT/'build_contract.json');x.feature_semantics='CIC legacy arithmetic validated on 1908 windows; full-capture boundaries and all 77 fields additionally match 202 original controls'
    x.flow_unit_by_origin={'preserved_other_eight':'original CICFlowMeter flow windows','rebuilt_DoS_DDoS':'CICFlowMeter 120s/FIN windows, same packet window for 76 statistics and official netFound tokens'}
    x.split_policy='No active split modified. Regenerate row plans using split_group_id (conservative cross-capture bidirectional tuple groups); temporal splits must account for full start/end interval.'
    nodes=np.concatenate((legacy_nodes,additional));np.save(dest/'endpoint_id_to_ipv4_port.npy',nodes)
    torch.save(x, PT)
    result={'rows':n,'preserved_rows':nold,'new_DoS_DDoS_rows':n-nold,'csv_rows_equal_pt_rows':True,'msg_shape':list(x.msg.shape),
            'embedding_shape':list(x.netfound_emb.shape),'class_counts':{NAMES[i]:int((x.attack==i).sum()) for i in range(10)},
            'all_target_real_time_valid':bool(x.real_time_valid[nold:].all()),'all_target_embedding_valid':bool(x.alignment_valid[nold:].all()),
            'all_target_finite':bool(torch.isfinite(x.msg[nold:]).all() and torch.isfinite(x.netfound_emb[nold:]).all()),
            'original_other_eight_numeric_inputs_bit_identical':True,'legacy_missing_time_rows_preserved':int((~x.real_time_valid[:nold]).sum()),
            'original_files_untouched':True,'new_experiments_started':False,'pt':str(PT),'pt_sha256':sha(PT),'csv':str(CSV),'csv_sha256':csv_receipt['sha256'],
            'node_ids_preserved_and_extended':True,'node_count':len(nodes),'raw_numeric_finite':raw_finite,
            'normalization_range':[float(x.msg[nold:].min()),float(x.msg[nold:].max())],
            'not_a_global_label_repair':'other eight classes only audited; original conflicts/missing-time flags remain; 447620 target windows lack complete packet GT signal'}
    (dest/'build_complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

