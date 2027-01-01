#pragma once
#include "kv.hpp"
namespace cheetah_soft_rs {
inline Matrix matrix(const RS &rs, const F *s, const double *p, int width) {
    Matrix m(rs.n);
    for (auto &row : m) {
        row.reserve(width);
        double sum = 0;
        for (int j = 0; j < width; ++j, ++s, ++p) {
            if (*s >= rs.size || !(*p >= 0 && *p <= 1) ||
                (j && *p > row[0].probability))
                throw std::invalid_argument("invalid hypothesis");
            for (auto entry : row)
                if (entry.symbol == *s) throw std::invalid_argument("duplicate");
            sum += *p;
            row.push_back({*s, *p});
        }
        if (sum <= 0 || sum > 1 + 1e-10) throw std::invalid_argument("invalid mass");
    }
    return m;
}
}
