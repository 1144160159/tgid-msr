"""Encode one released CIC-window token shard and compare the vectors by effective input ID."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pyarrow as pa
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/ToN/flow_sources'
sys.path.insert(0,str(ROOT/'preprocessing/sources/netFound/src'))
from netFoundConfigs import netFoundBase
from modules.netFoundModels import netFoundLanguageModelling
from modules.netFoundTokenizer import netFoundTokenizer
from modules.netFoundDataCollator import SimpleDataCollator
from netFoundInference import encode_batch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shard', help='Arrow filename under data/ToN/flow_sources/token_shards')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if Path(a.shard).name != a.shard:
        p.error('use a registered shard filename')
    with pa.memory_map(str(DATA/'token_shards'/a.shard),'r') as f:
        table=pa.ipc.open_stream(f).read_all()
    ids=table['unique_id'].to_numpy()
    config=netFoundBase()
    config.pretraining=False
    model=netFoundLanguageModelling.from_pretrained(str(ROOT/'data/netFound-base'),config=config)
    model=model.to(a.device,dtype=torch.bfloat16).eval()
    tokenizer=netFoundTokenizer(config=config)
    tokenizer.pretraining=True
    tokenizer.raw_labels=True
    collate=SimpleDataCollator(pad_token_id=tokenizer.pad_token_id)
    embeddings=np.empty((len(table),768),np.float16)
    for j in range(0,len(table),256):
        encoded=tokenizer(table.slice(j,256).drop(['unique_id']).to_pydict())
        examples=[{k:v[i] for k,v in encoded.items()} for i in range(len(encoded['input_ids']))]
        n=len(examples)
        examples.extend([examples[-1]]*(256-n))
        values,_=encode_batch(collate(examples),model)
        embeddings[j:j+n]=values[:n].numpy()
    catalog=json.loads((DATA/'catalog_complete.json').read_text())
    index=np.full(catalog['unique_inputs'],-1,np.int64)
    start=0
    for row in catalog['captures']:
        mapping=np.load(DATA/'embedding_maps'/(row['capture']+'.npy'))
        index[mapping]=start+np.arange(len(mapping))
        start+=len(mapping)
    if np.any(index[ids]<0):
        raise ValueError('Encoded input absent from the physical flow mapping')
    windows=np.load(DATA/'new_embeddings/embeddings.npy',mmap_mode='r')
    np.testing.assert_array_equal(embeddings,windows[index[ids]])
    with a.output.open('xb') as f:
        np.savez(f,unique_ids=ids,embeddings=embeddings)
    print(json.dumps(dict(shard=a.shard,verified_embeddings=len(ids),width=768,bit_equal=True)))


if __name__=='__main__':
    main()
