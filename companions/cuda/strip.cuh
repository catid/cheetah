#pragma once
#include <cuda.h>

namespace cheetah_cuda::detail {
using Gate=unsigned long long;
template<bool wide> D void fold(byte *row,U j,uint4 x){
    if constexpr(wide){
        auto p=(U*)row+(j>>2)*16+(j&3)*2;
        atomicXor(p,x.x); atomicXor(p+1,x.y);
        atomicXor(p+8,x.z); atomicXor(p+9,x.w);
    }else{
        auto p=(U*)row+j*4;
        atomicXor(p,x.x); atomicXor(p+1,x.y);
        atomicXor(p+2,x.z); atomicXor(p+3,x.w);
    }
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
D void prefetch(const CUtensorMap *map,byte *buf,Gate &gate,int y) {
    U token=__cvta_generic_to_shared(&gate);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"::"r"(token):"memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];"::"r"(unsigned(__cvta_generic_to_shared(buf))),
                 "l"(map),"r"(blockIdx.x*128),"r"(y),"r"(token):"memory");
}
D void await_tile(Gate &gate,U parity) {
    U ready;
    do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
                     " selp.u32 %0,1,0,p;}" : "=r"(ready):
                     "r"(unsigned(__cvta_generic_to_shared(&gate))),"r"(parity):"memory");
    }while(!ready);
}
#else
D void prefetch(const CUtensorMap *,byte *,Gate &,int) {}
D void await_tile(Gate &,U) {}
#endif
// 128 B columns per CTA. Register endpoints remove two shared exchanges.
// Split strips reduce in the destination, never in a K-shard allocation.
template<bool wide,bool bulk>
__global__ void strip(Code c,const byte *src,byte *dst,U *dirty,const __grid_constant__ CUtensorMap map){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    constexpr bool use_tma = false;
#else
    constexpr bool use_tma = bulk;
#endif
    __shared__ uint4 v[64][8];
    __shared__ alignas(128) byte buf[bulk?2:1][bulk?8192:1];
    __shared__ Gate gate[2];
    U p=threadIdx.x/8,lane=threadIdx.x%8,j=blockIdx.x*8+lane;
    if constexpr(use_tma){
        if(!threadIdx.x){
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],1;"
                " fence.proxy.async.shared::cta;"::"r"(unsigned(__cvta_generic_to_shared(gate))),
                "r"(unsigned(__cvta_generic_to_shared(gate+1))):"memory");
            prefetch(&map,buf[0],gate[0],blockIdx.y*64);
        }
        __syncthreads();
    }
    uint4 left={},right={};
    U stride=gridDim.y*64;
    for(U base=blockIdx.y*64,it=0;base<c.k;base+=stride,++it){
        uint4 x,y;
        if constexpr(use_tma){
            U b=it&1;
            if(!threadIdx.x && base+stride<c.k)
                prefetch(&map,buf[b^1],gate[b^1],base+stride);
            await_tile(gate[b],(it>>1)&1);
            x=get<wide>(buf[b]+256*p,lane);
            y=get<wide>(buf[b]+256*p+128,lane);
        }else{
            const byte *r=src+size_t(base+2*p)*c.bytes;
            x=get<wide>(r,j); y=get<wide>(r+c.bytes,j);
        }
#pragma unroll
        for(int s=0;s<6;s++){
            U d=1u<<s,lo=p+(p&~(d-1)),hi=lo+d;
            F w=tw(c,base+64+lo,s);
            if(s){
                __syncthreads();
                x=v[lo][lane]; y=v[hi][lane];
            }else if(it) __syncthreads();
            butterfly<wide,Kernel::constant,true>(x,y,w,nullptr);
            if(s!=5){ v[lo][lane]=x; v[hi][lane]=y; }
        }
        left=add(left,x);right=add(right,y);
    }
    if(gridDim.y!=1){
        fold<wide>(dst+size_t(p)*c.bytes,j,left);
        fold<wide>(dst+size_t(p+32)*c.bytes,j,right);
        return;
    }
    __syncthreads();
#pragma unroll
    for(int s=5;s>=0;s--){
        U d=1u<<s,lo=p+(p&~(d-1)),hi=lo+d;
        if(s<5){
            __syncthreads();
            left=v[lo][lane]; right=v[hi][lane];
        }
        butterfly<wide,Kernel::constant,false>(left,right,tw(c,lo,s),nullptr);
        if(s){v[lo][lane]=left;v[hi][lane]=right;}
    }
    auto parity=src+size_t(c.k)*c.bytes;
    emit<wide>(c,dst,parity,dirty,2*p,j,left);
    emit<wide>(c,dst,parity,dirty,2*p+1,j,right);
}
template<bool wide>
void strips(Code c, const byte *src,byte *dst,U *dirty,cudaStream_t stream,Kernel method){
    CUtensorMap map{};
    bool bulk=method==Kernel::tma;
    if (bulk) {
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr,strip<wide,true>));
        bulk = attr.ptxVersion >= 90;
    }
    U split=method==Kernel::fused?1u:(c.k==4032?(bulk?7u:21u):std::min(c.k/64,5u));
    if(method==Kernel::split) if(auto s=std::getenv("CHEETAH_SPLIT")) split=std::clamp(std::atoi(s),1,int(c.k/64));
    if(bulk){
        cuuint64_t dims[]={c.bytes,c.k},pitch[]={c.bytes};
        cuuint32_t tile[]={128,64},step[]={1,1};
        auto rc=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<byte*>(src),
            dims,pitch,tile,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if(rc!=CUDA_SUCCESS) throw std::runtime_error("TMA descriptor");
    }
    if(split>1) check(cudaMemsetAsync(dst,0,size_t(c.bytes)*64,stream));
    auto kernel=bulk?strip<wide,true>:strip<wide,false>;
    kernel<<<dim3(c.bytes/128,split),256,0,stream>>>(c,src,dst,dirty,map);
    check(cudaGetLastError());
    if(split>1){
        auto parity=src+size_t(c.k)*c.bytes;
        c.k=64;
        launch_tile<wide,Kernel::constant,false,0>(c,dst,dst,parity,dirty,stream);
    }
}
}
