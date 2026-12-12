/* Streaming capture/5-tuple statistics for exact netFound input alignment.
 * CIC feature calculations follow BasicFlow.java (ahlashkari/CICFlowMeter,
 * 1d35837), including its historical first-packet, subflow and idle semantics.
 * See ton_rebuild/CICFlowMeter-LICENSE.txt. Physical timestamps are separate.
 * Never labels flows; annotation and embedding checks happen downstream.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/time.h>
extern "C" {
struct pcap; typedef struct pcap pcap_t;
struct pcap_pkthdr { timeval ts; uint32_t caplen,len; };
pcap_t *pcap_open_offline_with_tstamp_precision(const char*,unsigned int,char*);
int pcap_next_ex(pcap_t*,pcap_pkthdr**,const unsigned char**);
int pcap_datalink(pcap_t*); const char *pcap_geterr(pcap_t*); void pcap_close(pcap_t*);
struct evp_md_ctx_st; struct evp_md_st;
evp_md_ctx_st *EVP_MD_CTX_new(); void EVP_MD_CTX_free(evp_md_ctx_st*);
const evp_md_st *EVP_sha256();
int EVP_DigestInit_ex(evp_md_ctx_st*,const evp_md_st*,void*);
int EVP_DigestUpdate(evp_md_ctx_st*,const void*,size_t);
int EVP_DigestFinal_ex(evp_md_ctx_st*,unsigned char*,unsigned int*);
}
using ll=int64_t;
struct Digest {
 evp_md_ctx_st *p=EVP_MD_CTX_new();
 Digest(){EVP_DigestInit_ex(p,EVP_sha256(),nullptr);}~Digest(){EVP_MD_CTX_free(p);}
 void add(const void*x,size_t n){EVP_DigestUpdate(p,x,n);}
 std::string hex(){unsigned char a[32];unsigned n;EVP_DigestFinal_ex(p,a,&n);std::ostringstream s;for(auto c:a)s<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c);return s.str();}
};
struct Stats {
 ll n=0;long double mean=0,m2=0,sum=0;double lo=0,hi=0;
 void add(double x){if(n==0)lo=hi=x;else {lo=std::min(lo,x);hi=std::max(hi,x);}n++;long double d=x-mean;mean+=d/n;m2+=d*(x-mean);sum+=x;}
 double avg()const{return n?double(mean):0;}double var()const{return n>1?double(std::max((long double)0,m2)/(n-1)):0;}double sd()const{return std::sqrt(var());}
};
struct Bulk {
 ll begin=0,last=0,tmp_count=0,tmp_size=0,states=0,packets=0,bytes=0,duration=0;
 void add(ll t,int size){if(size<=0)return;if(begin==0||t-last>1000000){begin=last=t;tmp_count=1;tmp_size=size;return;}tmp_count++;tmp_size+=size;if(tmp_count==4){states++;packets+=tmp_count;bytes+=tmp_size;duration+=t-begin;}else if(tmp_count>4){packets++;bytes+=size;duration+=t-last;}last=t;}
};
static uint16_t u16(const unsigned char*p){return uint16_t(p[0])<<8|p[1];}
static uint32_t u32(const unsigned char*p){return uint32_t(p[0])<<24|uint32_t(p[1])<<16|uint32_t(p[2])<<8|p[3];}
static std::string ip(uint32_t x){return std::to_string(x>>24)+"."+std::to_string((x>>16)&255)+"."+std::to_string((x>>8)&255)+"."+std::to_string(x&255);}
struct Key {uint32_t a,b;uint16_t ap,bp;uint8_t proto;bool operator==(const Key&o)const{return a==o.a&&b==o.b&&ap==o.ap&&bp==o.bp&&proto==o.proto;}};
struct KeyHash {size_t operator()(const Key&k)const{uint64_t x=(uint64_t(k.a)<<32)|k.b;x^=(uint64_t(k.ap)<<16)|k.bp;x^=uint64_t(k.proto)*0x9e3779b97f4a7c15ULL;x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;return x^(x>>31);}};
struct Packet {uint32_t src,dst;uint16_t sp,dp;uint8_t proto,flags;int payload,header,window;};
static bool decode(const unsigned char*b,size_t n,int link,Packet&p){
 size_t o=0;uint16_t ether=0;
 if(link==1){if(n<14)return false;o=14;ether=u16(b+12);while(ether==0x8100||ether==0x88a8){if(n<o+4)return false;ether=u16(b+o+2);o+=4;}}
 else if(link==113){if(n<16)return false;o=16;ether=u16(b+14);}
 else if(link==276){if(n<20)return false;o=20;ether=u16(b);}
 else if(link==101||link==12){o=0;ether=0x0800;}
 else return false;
 if(ether!=0x0800||n<o+20||b[o]>>4!=4)return false;
 size_t ihl=(b[o]&15)*4;int total=u16(b+o+2);if(ihl<20||n<o+ihl||total<int(ihl))return false;
 if(u16(b+o+6)&0x1fff)return false;
 p.proto=b[o+9];if(p.proto!=6&&p.proto!=17)return false;
 p.src=u32(b+o+12);p.dst=u32(b+o+16);size_t l4=o+ihl;
 if(n<l4+(p.proto==6?20:8))return false;
 p.sp=u16(b+l4);p.dp=u16(b+l4+2);p.header=p.proto==6?(b[l4+12]>>4)*4:8;
 if(p.header<(p.proto==6?20:8)||n<l4+p.header||total<int(ihl)+p.header)return false;
 p.payload=std::max(0,int(std::min(n-o,size_t(total)))-int(ihl)-p.header);
 p.flags=p.proto==6?b[l4+13]:0;p.window=p.proto==6?u16(b+l4+14):0;return true;
}
struct Flow {
 Packet first{};ll start=0,last=0,min_ns=0,max_ns=0,count=0,inversions=0;
 Stats len[2],iat[2],alllen,alli,active,idle;ll lastdir[2]={0,0},headers[2]={0,0};
 ll flags[8]={0,0,0,0,0,0,0,0};int init_fwd=0,init_bwd=0,minseg=0;ll actdata=0;
 ll active_start=0,active_end=0;Bulk bulk;Digest digest;
 void add(const Packet&p,ll ns,const unsigned char*bytes,uint32_t caplen,uint32_t wire,int link){
  ll t=ns/1000;bool f=count==0||(p.src==first.src);int d=f?0:1;
  // The historical Java byte-array identity check routes bulk packets to Bwd.
  bulk.add(t,p.payload);
  // Historical subflow predicate is true for every epoch-microsecond packet.
  if(t-active_end>5000000){if(active_end-active_start>0)active.add(active_end-active_start);idle.add(t-active_end);active_start=t;active_end=t;}else active_end=t;
  if(count==0){first=p;start=last=ns;min_ns=max_ns=ns;init_fwd=p.window;minseg=p.header;active_start=active_end=t;alllen.add(p.payload);}
  else{alli.add((ns-last)/1000.0);if(ns<last)inversions++;}
  if(len[d].n)iat[d].add((ns-lastdir[d])/1000.0);
  len[d].add(p.payload);alllen.add(p.payload);headers[d]+=p.header;lastdir[d]=ns;
  if(!f)init_bwd=p.window;else{minseg=std::min(minseg,p.header);if(count>0&&p.payload>0)actdata++;}
  for(int i=0;i<8;i++)flags[i]+=(p.flags>>i)&1;
  min_ns=std::min(min_ns,ns);max_ns=std::max(max_ns,ns);last=ns;count++;
  uint64_t tstamp=ns;uint32_t l=link;digest.add(&tstamp,8);digest.add(&wire,4);digest.add(&caplen,4);digest.add(&l,4);digest.add(bytes,caplen);
 }
 std::vector<double> features()const{
  double duration=(last-start)/1000.0;double seconds=duration/1e6;
  std::vector<double> v;auto add=[&](double x){v.push_back(std::isfinite(x)?x:0);};
  add(duration);add(first.proto);add(len[0].n);add(len[1].n);add(len[0].sum);add(len[1].sum);
  for(int d=0;d<2;d++){add(len[d].hi);add(len[d].lo);add(len[d].avg());add(len[d].sd());}
  add(seconds?(len[0].sum+len[1].sum)/seconds:0);add(seconds?count/seconds:0);
  auto stat=[&](const Stats&s){add(s.avg());add(s.sd());add(s.hi);add(s.lo);};stat(alli);
  for(int d=0;d<2;d++){add(iat[d].sum);stat(iat[d]);}
  add(bool(first.flags&8));add(0);add(bool(first.flags&32));add(0);add(headers[0]);add(headers[1]);
  add(seconds>0?len[0].n/seconds:0);add(seconds>0?len[1].n/seconds:0);
  add(alllen.lo);add(alllen.hi);add(alllen.avg());add(alllen.sd());add(alllen.var());
  for(int i=0;i<6;i++)add(flags[i]);add(flags[7]);add(flags[6]);add(len[0].n?len[1].n/len[0].n:0);add(alllen.sum/count);add(len[0].avg());add(len[1].avg());
  add(0);add(0);add(0);add(bulk.states?bulk.bytes/bulk.states:0);add(bulk.states?bulk.packets/bulk.states:0);add(bulk.duration?ll(bulk.bytes/(bulk.duration/1e6)):0);
  add(len[0].n/count);add(ll(len[0].sum)/count);add(len[1].n/count);add(ll(len[1].sum)/count);
  add(init_fwd);add(init_bwd);add(actdata);add(minseg);stat(active);stat(idle);
  if(v.size()!=77)throw std::runtime_error("77 numeric fields required");return v;
 }
};
