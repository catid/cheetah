#include "fafft/regime2a_frobenius_ars.hpp"

#include <stdexcept>

namespace fafft {

std::unique_ptr<IErasureCodec> make_regime2a_codec_with_kernels(
    const ScheduleConfig& sc,
    uint8_t variant_tag,
    const r2a::R2AKernelTable* kernels) {
    Regime2AOptions opts{};
    opts.kernels = kernels;
    switch (variant_tag) {
        case kRegime2AVariant3A_Direct:
            return std::make_unique<Regime2AVariant3ACodec>(sc, opts);
        case kRegime2AVariant3B_Rem:
            return std::make_unique<Regime2AVariant3BCodec>(sc, false, opts);
        case kRegime2AVariant3B_Eval:
            return std::make_unique<Regime2AVariant3BCodec>(sc, true, opts);
        case kRegime2AVariant4B_Rem:
            return std::make_unique<Regime2AVariant4BCodec>(sc, false, opts);
        case kRegime2AVariant4B_Eval:
            return std::make_unique<Regime2AVariant4BCodec>(sc, true, opts);
        case kRegime2AVariant4C_Rem:
            return std::make_unique<Regime2AVariant4CCodec>(sc, false, opts);
        case kRegime2AVariant4C_Eval:
            return std::make_unique<Regime2AVariant4CCodec>(sc, true, opts);
        default:
            if (sc.N > 65536u) {
                return std::make_unique<Regime2AVariant4CCodec>(sc, false, opts);
            }
            if (sc.family == CodecFamily::Regime2A_FrobeniusDeg4 || sc.symbol_bits == 32u || sc.N > 32896u) {
                return std::make_unique<Regime2AVariant4BCodec>(sc, false, opts);
            }
            return std::make_unique<Regime2AVariant3BCodec>(sc, false, opts);
    }
}

std::unique_ptr<IErasureCodec> make_regime2a_codec(const ScheduleConfig& sc, uint8_t variant_tag) {
    return make_regime2a_codec_with_kernels(sc, variant_tag, nullptr);
}

}  // namespace fafft
