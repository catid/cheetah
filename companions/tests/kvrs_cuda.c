#include <cheetah/cheetah_kvrs.h>
#include <cheetah/cheetah_kvrs_cuda.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int matches(const uint16_t *w, int n, void *ref) {
    return !memcmp(w,ref,n*sizeof(*w));
}
int main(void) {
    cheetah_kvrs_plan *rs = NULL;
    cheetah_kvrs_cuda_plan *gpu = NULL;
    uint16_t data[32], words[128];
    double p[128];
    uint8_t messages[64], ok[2];
    CHECK(!cheetah_kvrs_create(&rs,64,32));
    CHECK(!cheetah_kvrs_cuda_create(&gpu,2));
    uint32_t crc = ~0u;
    for (int i = 0; i < 28; ++i) {
        data[i] = (33*i+17)&255;
        crc ^= data[i];
        for (int j = 0; j < 8; ++j) crc = (crc>>1)^((0u-(crc&1))&0xedb88320u);
    }
    for (int i = 0; i < 4; ++i) data[28+i] = (~crc>>(8*i))&255;
    CHECK(!cheetah_kvrs_encode(rs,data,words));
    data[31] ^= 1;
    CHECK(!cheetah_kvrs_encode(rs,data,words+64));
    for (int i = 0; i < 128; ++i) p[i] = 1;
    words[37] ^= 7;
    memset(messages,0x55,sizeof(messages));
    CHECK(cheetah_kvrs_cuda_decode(gpu,3,words,p,1,messages,ok) == -1);
    CHECK(!cheetah_kvrs_cuda_decode(gpu,2,words,p,1,messages,ok));
    CHECK(ok[0] && !ok[1]);
    for (int i = 0; i < 32; ++i) CHECK(messages[i] == words[i] && messages[32+i] == 0x55);
    uint16_t s[128], cpu[64];
    words[37] ^= 7;
    for (int i = 0; i < 64; ++i) {
        s[2*i] = words[i] ^ (i < 5);
        s[2*i+1] = s[2*i] ^ 1;
        p[2*i] = i < 5 ? 0.51 : 1;
        p[2*i+1] = 1 - p[2*i];
    }
    CHECK(!cheetah_kvrs_decode(rs,s,p,2,64,matches,words,cpu));
    memset(messages,0,sizeof(messages));
    CHECK(!cheetah_kvrs_cuda_decode(gpu,1,s,p,2,messages,ok));
    CHECK(ok[0]);
    for (int i = 0; i < 32; ++i) CHECK(messages[i] == cpu[i]);
    cheetah_kvrs_cuda_destroy(gpu);
    cheetah_kvrs_destroy(rs);
    return 0;
}
