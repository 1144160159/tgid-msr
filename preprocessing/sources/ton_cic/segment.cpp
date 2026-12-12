// CICFlowMeter 1d35837 boundary semantics, paired with the validated legacy
// arithmetic in features.hpp. netFound tokens retain the official relative
// sequence, direction, 10 ms burst, 6 packet and 12 burst definitions.
#include "features.hpp"
#include <filesystem>
#include <map>
struct LabelInterval {ll lo,hi;unsigned mask;int file;ll line;std::string uid;ll bro;};
struct Burst {ll start,last,iat;bool dir;uint32_t bytes=0,count=0;std::vector<uint16_t> tokens;};
struct Segment {
 Flow f;std::vector<Burst> bursts[2];ll previous[2]={-1,-1};
 uint32_t seqbase=0,ackbase=0,source=0;unsigned mask=0;ll unknown=0,ambiguous=0;
 LabelInterval first_annotation{};bool has_annotation=false;
 bool sample=false;std::vector<std::pair<ll,std::vector<unsigned char>>> packets;std::vector<uint32_t> wires;
 void add(const Packet&p,ll ns,const unsigned char*b,uint32_t cap,uint32_t wire,int link,const std::vector<LabelInterval>*ev){
  bool seen=false,missing=false;unsigned m=0;
  if(ev)for(const auto&e:*ev){if(e.lo>ns+1000)break;if(e.hi+1000<ns)continue;seen=true;m|=e.mask;missing|=e.mask==0;if(!has_annotation&&e.mask){first_annotation=e;has_annotation=true;}}
  unknown+=!seen||missing;ambiguous+=bool(m&&(m&(m-1)));mask|=m;
  if(sample){if(f.count<1000){packets.emplace_back(ns,std::vector<unsigned char>(b,b+cap));wires.push_back(wire);}else{packets.clear();wires.clear();sample=false;}}
  size_t o=link==113?16:link==276?20:link==1?14:0;
  if(link==1){uint16_t e=u16(b+12);while(e==0x8100||e==0x88a8){e=u16(b+o+2);o+=4;}}
  int ihl=(b[o]&15)*4;size_t l4=o+ihl;uint32_t seq=0,ack=0;
  if(!f.count)source=p.src;
  if(p.proto==6){seq=u32(b+l4+4);ack=u32(b+l4+8);if(!f.count){seqbase=seq;if(ack)ackbase=ack;}else if(f.count==1&&ackbase==0)ackbase=seq;
   seq-=p.src==source?seqbase:ackbase;
   if(p.src==source)ack=ackbase?ack-ackbase:0;else ack-=seqbase;
  }
  uint32_t direction_source=source;
  auto internal=[](uint32_t ip){return (ip>>24)==127||(ip>>16)==0xa9e7;};
  if(internal(p.src))direction_source=p.src;else if(internal(p.dst))direction_source=p.dst;
  int d=p.src==direction_source?0:1;auto&v=bursts[d];
  bool fresh=previous[d]<0||ns-previous[d]>10000000;
  if(fresh&&v.size()<13){ll iat=v.empty()?0:ns-v.back().start;v.push_back(Burst{ns,ns,iat,d==0});}
  previous[d]=ns;
  if(v.size()<=12&&!v.empty()){
   auto&z=v.back();z.last=ns;
   if(z.count<6){z.count++;z.bytes+=u16(b+o+2);
    auto put=[&](uint16_t x){z.tokens.push_back(x);};
    put(ihl);put(b[o+1]);put(u16(b+o+2));put(u16(b+o+6)>>13);put(b[o+8]);
    if(p.proto==6){put(p.flags);put(p.window);put(seq>>16);put(seq&65535);put(ack>>16);put(ack&65535);put(u16(b+l4+18));}
    else put(u16(b+l4+4));
    size_t payload=l4+p.header;for(int i=0;i<6;i++){unsigned a=payload+2*i<cap&&2*i<p.payload?b[payload+2*i]:0;unsigned c=payload+2*i+1<cap&&2*i+1<p.payload?b[payload+2*i+1]:0;put((a<<8)|c);}
   }
  }
  f.add(p,ns,b,cap,wire,link);
 }
};
static std::string identity(Key k){std::pair<std::string,int>a{ip(k.a),k.ap},b{ip(k.b),k.bp};if(b<a)std::swap(a,b);return std::to_string(k.proto)+"|"+a.first+"|"+std::to_string(a.second)+"|"+b.first+"|"+std::to_string(b.second);}
static Key key(const Packet&p){Key k{p.src,p.dst,p.sp,p.dp,p.proto};if(k.a>k.b||(k.a==k.b&&k.ap>k.bp)){std::swap(k.a,k.b);std::swap(k.ap,k.bp);}return k;}
static uint32_t fromip(std::string s){std::replace(s.begin(),s.end(),'.',' ');std::istringstream f(s);uint32_t a,b,c,d;f>>a>>b>>c>>d;return(a<<24)|(b<<16)|(c<<8)|d;}
static Key fromid(std::string s){std::replace(s.begin(),s.end(),'|',' ');std::istringstream f(s);int pr,sp,dp;std::string si,di;f>>pr>>si>>sp>>di>>dp;Packet p{};p.src=fromip(si);p.dst=fromip(di);p.sp=sp;p.dp=dp;p.proto=pr;return key(p);}
template<class T>void bin(std::ostream&o,T x){o.write(reinterpret_cast<char*>(&x),sizeof(x));}
int main(int argc,char**argv){
 if(argc!=6){std::cerr<<"segment INPUT OUT_PREFIX NUMERIC_HEADER INTERVALS.tsv target|all|whole\n";return 2;}
 bool target=std::string(argv[5])=="target",whole=std::string(argv[5])=="whole";std::string prefix=argv[2];
 std::unordered_map<Key,std::vector<LabelInterval>,KeyHash> annotation;
 if(target){std::ifstream in(argv[4]);if(!in)throw std::runtime_error("missing interval annotation");std::string s;while(std::getline(in,s)){std::istringstream z(s);std::string id;LabelInterval e;z>>id>>e.lo>>e.hi>>e.mask>>e.file>>e.line>>e.uid>>e.bro;annotation[fromid(id)].push_back(e);}for(auto&kv:annotation)std::sort(kv.second.begin(),kv.second.end(),[](auto&a,auto&b){return a.lo<b.lo;});}
 char err[256]={0};auto*p=pcap_open_offline_with_tstamp_precision(argv[1],1,err);if(!p){std::cerr<<err;return 2;}int link=pcap_datalink(p);
 std::ifstream hf(argv[3]);std::string names;std::getline(hf,names);if(names.empty())return 2;
 std::ofstream out(prefix+".csv"),tokens(prefix+".tokens",std::ios::binary),ledger(prefix+".ledger.csv");out<<std::setprecision(17);
 out<<"window_id,flow_identity,src_ip,src_port,dst_ip,dst_port,start_time_ns,end_time_ns,first_time_ns,last_time_ns,packet_count,time_inversions,packet_sha256,end_reason,gt_mask,gt_unknown_packets,gt_ambiguous_packets,gt_file,gt_line,bro_first_uid,bro_first_line,"<<names<<"\n";
 ledger<<"window_id,flow_identity,start_time_ns,end_time_ns,packets,end_reason,gt_mask,unknown_packets,ambiguous_packets,status\n";
 std::unordered_map<Key,std::unique_ptr<Segment>,KeyHash> current;std::map<std::string,ll> reasons,status;ll read=0,unsupported=0,wid=0,accepted=0,samples=0;ll maxduration=0;
 auto emit=[&](Key k,Segment&s,std::string reason){auto&f=s.f;ll id=wid++;reasons[reason]++;std::string state="accepted";
  if(f.count<2)state="single_packet_legacy_exclusion";else if(f.inversions)state="time_inversion";else if(target&&(s.unknown||s.ambiguous))state="unresolved_packet_GT";else if(target&&s.mask!=4&&s.mask!=8)state="non_target_or_mixed_GT";
  status[state]++;ledger<<id<<','<<identity(k)<<','<<f.min_ns<<','<<f.max_ns<<','<<f.count<<','<<reason<<','<<s.mask<<','<<s.unknown<<','<<s.ambiguous<<','<<state<<'\n';if(state!="accepted")return;
  accepted++;maxduration=std::max(maxduration,f.max_ns-f.min_ns);
  out<<id<<','<<identity(k)<<','<<ip(f.first.src)<<','<<f.first.sp<<','<<ip(f.first.dst)<<','<<f.first.dp<<','<<f.min_ns<<','<<f.max_ns<<','<<f.start<<','<<f.last<<','<<f.count<<','<<f.inversions<<','<<f.digest.hex()<<','<<reason<<','<<s.mask<<','<<s.unknown<<','<<s.ambiguous<<','<<s.first_annotation.file<<','<<s.first_annotation.line<<','<<s.first_annotation.uid<<','<<s.first_annotation.bro;for(double v:f.features())out<<','<<v;out<<'\n';
  std::vector<Burst*>bs;for(auto&v:s.bursts)for(auto&b:v)if(b.count)bs.push_back(&b);std::stable_sort(bs.begin(),bs.end(),[](auto*a,auto*b){return a->start<b->start;});if(bs.size()>12)bs.resize(12);
  bin<uint64_t>(tokens,id);bin<uint64_t>(tokens,(f.max_ns-f.min_ns)/1000);bin<uint16_t>(tokens,f.first.proto);bin<uint16_t>(tokens,bs.size());
  for(auto*b:bs){bin<uint8_t>(tokens,b->dir);bin<uint32_t>(tokens,b->bytes);bin<uint64_t>(tokens,ll(std::nearbyint(b->iat/1000.0)));bin<uint32_t>(tokens,b->count);bin<uint32_t>(tokens,b->tokens.size());tokens.write(reinterpret_cast<char*>(b->tokens.data()),b->tokens.size()*2);}
  if((s.sample||!target)&&s.packets.size()==size_t(f.count)&&samples<64){std::filesystem::create_directories(prefix+".samples");std::ofstream pc(prefix+".samples/"+std::to_string(id)+".pcap",std::ios::binary);bin<uint32_t>(pc,0xa1b23c4d);bin<uint16_t>(pc,2);bin<uint16_t>(pc,4);bin<uint32_t>(pc,0);bin<uint32_t>(pc,0);bin<uint32_t>(pc,262144);bin<uint32_t>(pc,link);for(size_t i=0;i<s.packets.size();i++){auto&r=s.packets[i];bin<uint32_t>(pc,r.first/1000000000LL);bin<uint32_t>(pc,r.first%1000000000LL);bin<uint32_t>(pc,r.second.size());bin<uint32_t>(pc,s.wires[i]);pc.write(reinterpret_cast<char*>(r.second.data()),r.second.size());}samples++;}
 };
 pcap_pkthdr*h;const unsigned char*b;int rc;
 while((rc=pcap_next_ex(p,&h,&b))>=0){if(rc==0)continue;read++;Packet pkt;if(!decode(b,h->caplen,link,pkt)){unsupported++;continue;}Key k=key(pkt);ll ns=ll(h->ts.tv_sec)*1000000000LL+h->ts.tv_usec;
  auto&ptr=current[k];Packet orientation{};bool preserve=false;
  if(ptr&&!whole&&(ns/1000-ptr->f.start/1000)>120000000){orientation=ptr->f.first;preserve=true;emit(k,*ptr,"timeout_120s");ptr.reset();}
  bool fresh=!ptr;if(fresh){ptr=std::make_unique<Segment>();ptr->sample=!target||KeyHash{}(k)%10000<5;}
  auto ei=annotation.find(k);ptr->add(pkt,ns,b,h->caplen,h->len,link,ei==annotation.end()?nullptr:&ei->second);
  if(preserve){ptr->f.first.src=orientation.src;ptr->f.first.dst=orientation.dst;ptr->f.first.sp=orientation.sp;ptr->f.first.dp=orientation.dp;}
  if(!fresh&&!whole&&(pkt.flags&1)){emit(k,*ptr,"FIN");current.erase(k);}
 }
 std::string error=rc==-1?pcap_geterr(p):"";pcap_close(p);
 std::vector<Key>keys;for(auto&kv:current)keys.push_back(kv.first);std::sort(keys.begin(),keys.end(),[](auto a,auto b){return identity(a)<identity(b);});for(auto k:keys)emit(k,*current[k],"capture_end");
 std::ofstream receipt(prefix+".json");receipt<<"{\"packets\":"<<read<<",\"unsupported_packets\":"<<unsupported<<",\"windows\":"<<wid<<",\"accepted\":"<<accepted<<",\"samples\":"<<samples<<",\"max_duration_ns\":"<<maxduration<<",\"linktype\":"<<link<<",\"truncated_capture\":"<<(error.empty()?"false":"true")<<",\"status\":{";bool first=true;for(auto&kv:status){if(!first)receipt<<',';first=false;receipt<<'\"'<<kv.first<<"\":"<<kv.second;}receipt<<"},\"end_reasons\":{";first=true;for(auto&kv:reasons){if(!first)receipt<<',';first=false;receipt<<'\"'<<kv.first<<"\":"<<kv.second;}receipt<<"}}\n";
 std::cerr<<"packets="<<read<<" windows="<<wid<<" accepted="<<accepted<<" capture_error="<<error<<'\n';return error.empty()?0:3;
}
