"""Build time-aware ToN signal for the 17 DoS/DDoS captures; stdlib only.

No labels are inferred from directory names. An accepted capture/5-tuple group
must have original Bro connections, all with an unambiguous, time-matched GT
label in {dos,ddos}. Unknown or mixed connections stay in the audit ledger.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import pickle
import struct
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

LABELS = ['normal', 'backdoor', 'ddos', 'dos', 'injection', 'mitm',
          'password', 'ransomware', 'scanning', 'xss']
MASKS = {s: 1 << i for i, s in enumerate(LABELS)}

def canonical(si, sp, di, dp, proto):
    a, b = sorted(((si, int(sp)), (di, int(dp))))
    return f'{proto}|{a[0]}|{a[1]}|{b[0]}|{b[1]}'

def ns(s):
    return int(Decimal(s) * 1000000000)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    gtroot=root/'SecuityEvents_GroundTruth_datasets/SecurityEvents_Network_datasets'
    # Covers the complete capture dates; this is only an indexing optimization.
    lo, hi = 1556120000, 1556300000
    annotations_by_time={};stats=[];digests={}
    for file_id in range(1,19):
        path=gtroot/f'GroundTruth_Network_{file_id}.csv'
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if sha in digests:
            stats.append(dict(file=file_id,sha256=sha,duplicate_of=digests[sha]));continue
        digests[sha]=file_id;total=retained=0;counts=collections.Counter()
        with path.open(encoding='utf-8-sig',newline='') as f:
            for line,r in enumerate(csv.DictReader(f),2):
                total+=1;t=int(r['ts'])
                if not lo<=t<=hi:continue
                proto={'tcp':6,'udp':17,'icmp':1,'icmpv6':58}.get(r['proto'].lower())
                if proto is None:continue
                label=r['type'].lower();counts[(label,proto)]+=1
                k=canonical(r['src_ip'],r['src_port'],r['dst_ip'],r['dst_port'],proto)
                key=(k,t);old=annotations_by_time.get(key)
                mask=MASKS.get(label,1<<30)
                if old is None:annotations_by_time[key]=(mask,file_id,line)
                else:annotations_by_time[key]=(old[0]|mask,old[1],old[2])
                retained+=1
        stats.append(dict(file=file_id,sha256=sha,rows=total,retained=retained,counts={str(k):v for k,v in counts.items()}))
        print(json.dumps(dict(stage='ground_truth',file=file_id,rows=total,retained=retained,keys=len(annotations_by_time))),flush=True)
    (out/'gt_inventory.json').write_text(json.dumps(stats,indent=2))
    bro_root=root/'Raw_datasets/network_data/Network_dataset_Bro/normal_attack_Bro'
    capture_summary=[]
    for family,count in [('DoS',5),('DDoS',12)]:
        for num in range(1,count+1):
            name=f'normal_{family}_{num}'
            bro_name='norma1_DoS_1' if family=='DoS' and num==1 else name
            path=bro_root/f'normal_{family}'/bro_name/'conn.log'
            records={};counts=collections.Counter();fields=None
            interval_file=(out/f'{name}.intervals.tsv').open('w')
            with path.open() as f:
                for line,text in enumerate(f,1):
                    if text.startswith('#fields'):
                        fields=text.rstrip('\n').split('\t')[1:];continue
                    if text.startswith('#'):continue
                    r=dict(zip(fields,text.rstrip('\n').split('\t')))
                    proto={'tcp':6,'udp':17,'icmp':1,'icmpv6':58}.get(r['proto'])
                    if proto is None:counts['unsupported_proto']+=1;continue
                    start=ns(r['ts']);duration=ns(r['duration']) if r['duration']!='-' else 0
                    t=(start+500000000)//1000000000
                    k=canonical(r['id.orig_h'],r['id.orig_p'],r['id.resp_h'],r['id.resp_p'],proto)
                    found=annotations_by_time.get((k,t),(0,0,0));mask=found[0]
                    interval_file.write('\t'.join(map(str,[k,start,start+duration,mask,found[1],found[2],r['uid'],line]))+'\n')
                    if mask==0:counts['unknown_gt_connections']+=1
                    elif mask & (mask-1):counts['conflicting_gt_connections']+=1
                    elif mask in (MASKS['dos'],MASKS['ddos']):counts['target_gt_connections']+=1
                    else:counts['other_gt_connections']+=1
                    old=records.get(k)
                    # count, OR labels, unknown count, min start, max end,
                    # first GT file/line, Bro uid/line, summed captured packet counts.
                    packet_sum=sum(int(r[x]) for x in ['orig_pkts','resp_pkts'] if r[x]!='-')
                    if old is None:
                        records[k]=[1,mask,int(mask==0),start,start+duration,found[1],found[2],r['uid'],line,packet_sum]
                    else:
                        old[0]+=1;old[1]|=mask;old[2]+=int(mask==0);old[3]=min(old[3],start);old[4]=max(old[4],start+duration);old[9]+=packet_sum
            interval_file.close()
            counts['unique_capture_tuples']=len(records)
            accepted={k:v for k,v in records.items() if v[2]==0 and v[1] in (MASKS['dos'],MASKS['ddos'])}
            counts['unambiguous_target_groups']=len(accepted)
            with (out/f'{name}.pkl').open('wb') as f:pickle.dump(records,f,protocol=4)
            with (out/f'{name}.accepted.tsv').open('w') as f:
                for k,v in sorted(accepted.items()):f.write(k+'\t'+'\t'.join(map(str,v))+'\n')
            summary=dict(capture=name,bro=str(path),bro_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),counts=dict(counts))
            capture_summary.append(summary);print(json.dumps(summary),flush=True)
    (out/'annotation_summary.json').write_text(json.dumps(capture_summary,indent=2))
    (out/'COMPLETE.json').write_text(json.dumps({'captures':len(capture_summary),'label_rule':'all_Bro_sessions_exact_ROUND_HALF_UP_GT_unique_target_label','window':[lo,hi]},indent=2))

if __name__=='__main__':main()
