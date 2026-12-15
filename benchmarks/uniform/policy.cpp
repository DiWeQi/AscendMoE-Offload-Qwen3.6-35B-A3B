#include "policy.h"
#include <acl/acl.h>
#include <chrono>
#include <cstdint>
using Clock15=std::chrono::steady_clock;
extern "C" int submit15(void** streams,int lanes,void** chunks,void** dst,
                        int32_t* changes,int n,int slots,int64_t* ns) {
    bool poll=lanes<0;
    if(poll) lanes=-lanes;
    if(lanes<1||lanes>4||n<0||n>128) return -1;
    auto start=Clock15::now();
    int err=0;
    for(int j=0;j<n&&!err;j++){
        int x=changes[2*j], slot=changes[2*j+1];
        if(x<0||x>=256||slot<0||slot>=slots){err=-2;break;}
        for(int p=0;p<2;p++){
            size_t bytes=(p?2:4)*1024*1024;
            auto src=static_cast<char*>(chunks[p*8+x/32])+(x%32)*bytes;
            auto target=static_cast<char*>(dst[p])+slot*bytes;
            err=aclrtMemcpyAsync(target,bytes,src,bytes,ACL_MEMCPY_HOST_TO_DEVICE,streams[j%lanes]);
            if(err)break;
        }
    }
    auto issued=Clock15::now();
    for(int k=0;k<lanes&&k<n;k++){
        if(poll && !err){
            aclrtStreamStatus state=ACL_STREAM_STATUS_NOT_READY;
            while(state==ACL_STREAM_STATUS_NOT_READY && Clock15::now()-issued<std::chrono::milliseconds(20)){
                int query=aclrtStreamQuery(streams[k],&state);
                if(query){err=query;break;}
            }
        }
        int rc=aclrtSynchronizeStream(streams[k]);
        if(!err)err=rc;
    }
    ns[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(issued-start).count();
    ns[1]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock15::now()-issued).count();
    return err;
}
