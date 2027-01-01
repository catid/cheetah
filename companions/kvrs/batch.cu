// RS(64,32), cost <= 64, so the minimal interpolant is at most
// linear in Y. Host prepares greedy points; all subsequent work is CUDA.
#include <cuda_runtime.h>
#include "kv.hpp"
#include <cstring>
#include <cheetah/cheetah_kvrs_cuda.h>
#include "matrix.hpp"
namespace cheetah_soft_rs {
using B=unsigned char;
using U=unsigned;
struct Job { uchar4 h[64]; };
struct Answer {B ok,word[32];};
struct Tables {
    B mul[65536],power[64][64],inv[256],scale[64];
};
__device__ U prod(const Tables *t,U a,U b){return t->mul[256*a+b];}
// Two Y coefficients of both Kötter basis polynomials, packed by byte.
__device__ U times4(const Tables *t,U a,U x){
    U ans=0;
    #pragma unroll
    for(int k=0;k<32;k+=8) ans|=prod(t,a,(x>>k)&255)<<k;
    return ans;
}
__global__ void batch64(const Tables *t,const Job *jobs,Answer *out){
    int lane=threadIdx.x,f=blockIdx.x;
    U lo=lane?0:0x01000001u,hi=0;
    U rank0=0,rank1=63;
    for(int i=0;i<64;i++){
        uchar4 p=jobs[f].h[i];
        if(p.x==255) break;
        int dx=p.z,dy=p.w;
        if(dy>1) continue;
        U a=(lane&dx)==dx?t->power[p.x][lane-dx]:0;
        U b=((lane+32)&dx)==dx?t->power[p.x][lane+32-dx]:0;
        U z=__reduce_xor_sync(~0u,times4(t,a,lo)^times4(t,b,hi));
        U d0=(z>>8)&255,d1=z>>24;
        if(!dy){d0=prod(t,p.y,d0)^(z&255);d1=prod(t,p.y,d1)^((z>>16)&255);}
        if(!(d0|d1)) continue;
        bool first=d0 && (!d1 || rank0<rank1);
        U ratio=first?prod(t,d1,t->inv[d0]):prod(t,d0,t->inv[d1]);
        U x=t->power[p.x][1];
        U left=__shfl_up_sync(~0u,lo,1),right=__shfl_up_sync(~0u,hi,1);
        U carry=__shfl_sync(~0u,lo,31);
        if(!lane){left=0;right=carry;}
        auto update=[&](U v,U prev){
            U shift=prev^times4(t,x,v);
            U other=v^times4(t,ratio,first?v<<16:v>>16);
            return first?(shift&65535)|(other&0xffff0000u):(other&65535)|(shift&0xffff0000u);
        };
        lo=update(lo,left);hi=update(hi,right);
        if(first) rank0+=2;else rank1+=2;
    }
    // Degree 64 can only occur in the final update of the losing row.
    // Divide A by B in A(X)+B(X)Y from high degree down. Full residual
    // validation rejects rational functions and quotients of degree >=32.
    if(rank1<rank0){lo>>=16;hi>>=16;}
    __shared__ B a[64],b[64],q[32],data[32];
    a[lane]=lo&255;a[lane+32]=hi&255;
    b[lane]=(lo>>8)&255;b[lane+32]=(hi>>8)&255;
    int deg=__reduce_max_sync(~0u,b[lane+32]?lane+32:b[lane]?lane:-1);
    if(!lane) out[f].ok=0;
    __syncwarp();
    if(deg<0 || deg>16) return;
    U inv=t->inv[b[deg]];
    for(int j=31;j>=0;j--){
        U c=prod(t,inv,a[deg+j]);
        __syncwarp();
        if(!lane) q[j]=c;
        if(lane<=deg) a[lane+j]^=prod(t,c,b[lane]);
        __syncwarp();
    }
    if(__any_sync(~0u,a[lane]|a[lane+32])) return;
    U val=0;
    for(int i=0;i<32;i++) val^=prod(t,q[i],t->power[lane][i]);
    data[lane]=prod(t,val,t->scale[lane]);
    __syncwarp();
    if(!lane){
        U crc=~0u;
        for(int i=0;i<28;i++){
            crc^=data[i];
            for(int j=0;j<8;j++) crc=(crc>>1)^((0u-(crc&1))&0xedb88320u);
        }
        U rx=0;
        for(int i=0;i<4;i++) rx|=U(data[i+28])<<(8*i);
        out[f].ok=rx==~crc;
    }
    out[f].word[lane]=data[lane];
}
static void cu(cudaError_t rc){require(rc==cudaSuccess,cudaGetErrorString(rc));}
}
#include <memory>
using namespace cheetah_soft_rs;
struct cheetah_kvrs_cuda_plan {
    RS rs{64,32};
    Tables *device = nullptr;
    Job *input = nullptr;
    Answer *output = nullptr;
    std::vector<Job> jobs;
    std::vector<Answer> answers;
    ~cheetah_kvrs_cuda_plan() {
        cudaFree(output);
        cudaFree(input);
        cudaFree(device);
    }
};

int cheetah_kvrs_cuda_create(cheetah_kvrs_cuda_plan **out, int capacity) try {
    if (!out || capacity < 1 || capacity > 8192) return -1;
    auto plan = std::make_unique<cheetah_kvrs_cuda_plan>();
    auto &rs = plan->rs;
    Tables table{};
    for (int i = 0; i < 256; ++i) {
        if (i) table.inv[i] = rs.div(1,i);
        for (int j = 0; j < 256; ++j) table.mul[256*i+j] = rs.mul(i,j);
    }
    for (int i = 0; i < 64; ++i) {
        table.scale[i] = rs.v[i];
        F x = 1;
        for (int j = 0; j < 64; ++j) {
            table.power[i][j] = x;
            x = rs.mul(x,rs.x[i]);
        }
    }
    plan->jobs.resize(capacity);
    plan->answers.resize(capacity);
    cu(cudaMalloc(&plan->device,sizeof(table)));
    cu(cudaMemcpy(plan->device,&table,sizeof(table),cudaMemcpyHostToDevice));
    cu(cudaMalloc(&plan->input,capacity*sizeof(Job)));
    cu(cudaMalloc(&plan->output,capacity*sizeof(Answer)));
    *out = plan.release();
    return 0;
} catch (...) { return -2; }

void cheetah_kvrs_cuda_destroy(cheetah_kvrs_cuda_plan *plan) { delete plan; }

int cheetah_kvrs_cuda_decode(cheetah_kvrs_cuda_plan *plan, int batch, const F *s,
    const double *p, int width, B *messages, B *accepted) try {
    if (!plan || !s || !p || !messages || !accepted || width < 1 || width > 16 ||
        batch < 1 || batch > int(plan->jobs.size())) return -1;
    for (int f = 0; f < batch; ++f) {
        int cost, at = 0;
        auto pi = matrix(plan->rs,s,p,width);
        auto &job = plan->jobs[f];
        for (auto [i,y,m] : plan->rs.assign(pi,64,cost))
            for (int d = 0; d < m; ++d)
                for (int h = 0; h <= d; ++h) job.h[at++] = make_uchar4(i,y,h,d-h);
        if (at < 64) job.h[at].x = 255;
        s += 64*width;
        p += 64*width;
    }
    cu(cudaMemcpy(plan->input,plan->jobs.data(),sizeof(Job)*batch,cudaMemcpyHostToDevice));
    batch64<<<batch,32>>>(plan->device,plan->input,plan->output);
    cu(cudaGetLastError());
    cu(cudaMemcpy(plan->answers.data(),plan->output,sizeof(Answer)*batch,cudaMemcpyDeviceToHost));
    for (int f = 0; f < batch; ++f) {
        accepted[f] = plan->answers[f].ok;
        if (accepted[f]) std::memcpy(messages+32*f,plan->answers[f].word,32);
    }
    return 0;
} catch (const std::invalid_argument &) { return -1; }
  catch (...) { return -2; }
