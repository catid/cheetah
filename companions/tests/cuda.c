#define _POSIX_C_SOURCE 200112L
#include <cheetah/cheetah_cuda.h>
#include <cheetah.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int parity(unsigned k, unsigned r, int mode) {
    enum { bytes = 128 };
    size_t size = (k+r)*bytes, need = 0;
    void *ptrs[320], *scratch = NULL, *device = NULL;
    unsigned char original[320*bytes], actual[320*bytes];
    unsigned *flag = NULL, bad, errors[32], count, erased = 2;
    CheetahOptions opts = cheetah_options_default();
    CheetahPlan *cpu = NULL;
    cheetah_cuda_plan *gpu = NULL;
    opts.num_threads = 1;
    CHECK(!cheetah_plan_create(k,r,&opts,&cpu));
    CHECK(!cheetah_plan_scratch_bytes(cpu,bytes,CHEETAH_OP_ENCODE,0,&need));
    if (need) CHECK(!posix_memalign(&scratch,64,need));
    for (unsigned i = 0; i < k+r; ++i) ptrs[i] = original+i*bytes;
    for (unsigned i = 0; i < k*bytes; ++i) original[i] = (unsigned char)(i*31+(i>>5));
    CHECK(!cheetah_plan_encode(cpu,bytes,(const void *const *)ptrs,ptrs+k,scratch,need));
    CHECK(!cudaMalloc(&device,size));
    CHECK(!cudaMalloc((void **)&flag,sizeof(*flag)));
    CHECK(!cudaMemcpy(device,original,k*bytes,cudaMemcpyHostToDevice));
    CHECK(!cheetah_cuda_create(&gpu,k,r,bytes,mode));
    CHECK(!cheetah_cuda_encode(gpu,device,NULL));
    CHECK(!cudaMemcpy(actual,device,size,cudaMemcpyDeviceToHost));
    CHECK(!memcmp(original,actual,size));
    CHECK(!cheetah_cuda_verify(gpu,device,flag,NULL,NULL));
    CHECK(!cudaMemcpy(&bad,flag,sizeof(bad),cudaMemcpyDeviceToHost) && !bad);
    CHECK(!cudaMemset((unsigned char *)device+2*bytes,0,bytes));
    CHECK(!cheetah_cuda_locate(gpu,device,NULL,0,errors,&count,NULL));
    CHECK(count == 1 && errors[0] == erased);
    CHECK(!cheetah_cuda_correct(gpu,device,NULL,0,errors,&count,NULL));
    CHECK(!cudaMemcpy(actual,device,size,cudaMemcpyDeviceToHost));
    CHECK(!memcmp(original,actual,size));
    CHECK(!cudaMemset((unsigned char *)device+2*bytes,0,bytes));
    CHECK(!cheetah_cuda_recover(gpu,device,&erased,1,NULL));
    CHECK(!cudaMemcpy(actual,device,size,cudaMemcpyDeviceToHost));
    CHECK(!memcmp(original,actual,size));
    cheetah_cuda_destroy(gpu);
    cheetah_plan_destroy(cpu);
    free(scratch);
    CHECK(!cudaFree(device) && !cudaFree(flag));
    return 0;
}

int main(void) {
    CHECK(!parity(10,4,CHEETAH_CUDA_SHARED));
    CHECK(!parity(256,64,CHEETAH_CUDA_SPLIT));
    CHECK(!parity(256,64,CHEETAH_CUDA_TMA));
    return 0;
}
