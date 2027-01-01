#include "../kvrs/kv.hpp"

int main() {
    using namespace cheetah_soft_rs;
    GF gf(65536);
    for (unsigned m = 0; m < 65536; ++m) {
        // Include unaligned output, growth, scalar tails and 288-symbol rows.
        unsigned n = m % 2 ? 288 : 1 + ((m >> 1) % 99);
        unsigned offset = (m >> 8) % 5;
        Poly src(n), got(n+1,F(m ^ 0x5aa5));
        for (unsigned i = 0; i < n; ++i) src[i] = F(i*1237 + m*11);
        Poly expected = got;
        if (m) {
            if (n + offset > expected.size()) expected.resize(n + offset);
            for (unsigned i = 0; i < n; ++i)
                expected[i+offset] ^= gf.mul(m,src[i]);
            trim(expected);
        }
        gf.axpy(got,src,m,offset);
        if (got != expected) return 1;
    }
}
