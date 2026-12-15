#pragma once
// B8/B16, uniform resident capacity from num_device_experts. One instance per layer per group.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
struct Policy {
    int step=0,last[256]{};
    double freq[256]{};
    int cap,owner[256];
    Policy(int n):cap(n) {
        std::fill_n(last,256,-1);
        for(int i=0;i<cap;i++) owner[i]=i;
    }
};
extern "C" Policy* create_policy(int cap) { return new Policy(cap); }
extern "C" void release_policy(Policy* p) { delete p; }
extern "C" int plan(Policy* p, const int32_t* ids, const float* weights,
                    int64_t* map, int32_t* changes, int rows) {
    bool protect[256]{};
    for(int r=0;r<rows;r++) {
        ++p->step;
        for(int j=0;j<8;j++) {
            int k=8*r+j, x=ids[k];
            if(x<0 || x>=256 || p->last[x]==p->step || !std::isfinite(weights[k])) return -1;
            protect[x]=true;
            p->last[x]=p->step;
        }
    }
    for(int x=0;x<256;x++) p->freq[x]=0.99*p->freq[x]+protect[x];
    std::fill_n(map,256,-1);
    for(int i=0;i<p->cap;i++) map[p->owner[i]]=i;
    int miss[128], n=0;
    for(int x=0;x<256;x++) if(protect[x] && map[x]<0) miss[n++]=x;
    if(!n) return 0;
    using Key=std::tuple<double,int,int>;
    Key keys[256];
    int m=0;
    for(int j=0;j<p->cap;j++) { int x=p->owner[j]; if(protect[x])continue;
        keys[m++]={p->freq[x],0,x};
    }
    if(m<n) return -2;
    std::partial_sort(keys,keys+n,keys+m);
    for(int j=0;j<n;j++) {
        int x=std::get<2>(keys[j]), slot=map[x];
        map[x]=-1;
        map[miss[j]]=slot;
        p->owner[slot]=miss[j];
        changes[2*j]=miss[j];
        changes[2*j+1]=slot;
    }
    return n;
}
extern "C" int rows_seen(Policy* p) { return p->step; }
