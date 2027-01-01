#define _POSIX_C_SOURCE 200112L
#include <cheetah.h>
#include <stdlib.h>
#include <cheetah/cheetah_kvrs.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int verify(const uint16_t *word, int n, void *ref) {
    return ref && memcmp(word,ref,n*sizeof(*word)) == 0;
}
static int check_wire(int n, int k, const uint16_t *word) {
    CheetahOptions opts = cheetah_options_default();
    opts.num_threads = 1;
    CheetahPlan *plan = NULL;
    uint8_t bytes[320][2];
    const void *data[160];
    void *parity[160], *scratch = NULL;
    size_t need = 0, stride = n > 256 ? 2 : 1;
    for (int i = 0; i < k; ++i) {
        bytes[i][0] = (uint8_t)word[i];
        bytes[i][1] = (uint8_t)(word[i] >> 8);
        data[i] = bytes[i];
    }
    for (int i = k; i < n; ++i) parity[i-k] = bytes[i];
    CHECK(!cheetah_plan_create(k,n-k,&opts,&plan));
    CHECK(!cheetah_plan_scratch_bytes(plan,stride,CHEETAH_OP_ENCODE,0,&need));
    if (need) CHECK(!posix_memalign(&scratch,64,need));
    CHECK(!cheetah_plan_encode(plan,stride,data,parity,scratch,need));
    for (int i = k; i < n; ++i)
        CHECK(word[i] == bytes[i][0]+(stride == 2 ? 256*bytes[i][1] : 0));
    cheetah_plan_destroy(plan);
    free(scratch);
    return 0;
}
int main(void) {
    cheetah_kvrs_plan *rs = NULL;
    CHECK(cheetah_kvrs_create(&rs,64,0) == -1);
    for (int n = 64; n <= 320; n += 256) {
        int k = n/2;
        uint16_t data[160], word[320], out[320], symbols[640];
        double pi[640];
        CHECK(cheetah_kvrs_create(&rs,n,k) == 0);
        for (int i = 0; i < k; ++i) data[i] = (i*37+13) & (n==64 ? 255 : 65535);
        CHECK(cheetah_kvrs_encode(rs,data,word) == 0);
        CHECK(!check_wire(n,k,word));
        CHECK(!memcmp(word,data,k*sizeof(*data)));
        for (int i = 0; i < n; ++i) {
            int wrong = i <= n/4;
            symbols[2*i] = word[i] ^ wrong;
            symbols[2*i+1] = symbols[2*i] ^ 1;
            pi[2*i] = wrong ? 0.51 : 1;
            pi[2*i+1] = 1 - pi[2*i];
            out[i] = 0xaaaa;
        }
        CHECK(cheetah_kvrs_decode(rs,symbols,pi,2,3*n,verify,NULL,out) == 1);
        for (int i = 0; i < n; ++i) CHECK(out[i] == 0xaaaa);
        CHECK(cheetah_kvrs_decode(rs,symbols,pi,2,3*n,verify,word,out) == 0);
        CHECK(!memcmp(word,out,n*sizeof(*word)));
        pi[0] = -1;
        CHECK(cheetah_kvrs_decode(rs,symbols,pi,2,3*n,verify,word,out) == -1);
        cheetah_kvrs_destroy(rs);
    }
    return 0;
}
