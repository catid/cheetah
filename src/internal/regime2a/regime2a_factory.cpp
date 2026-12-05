#include "fafft/regime2a_frobenius_ars.hpp"

#include <stdexcept>

namespace fafft {

std::unique_ptr<IErasureCodec> make_regime2a_codec(const ScheduleConfig& sc, uint8_t variant_tag) {
    switch (variant_tag) {
        case kRegime2AVariant3A_Direct:
            return std::make_unique<Regime2AVariant3ACodec>(sc);
        case kRegime2AVariant3B_Rem:
            return std::make_unique<Regime2AVariant3BCodec>(sc, false);
        case kRegime2AVariant3B_Eval:
            return std::make_unique<Regime2AVariant3BCodec>(sc, true);
        case kRegime2AVariant4B_Rem:
            return std::make_unique<Regime2AVariant4BCodec>(sc, false);
        case kRegime2AVariant4B_Eval:
            return std::make_unique<Regime2AVariant4BCodec>(sc, true);
        default:
            if (sc.family == CodecFamily::Regime2A_FrobeniusDeg4 || sc.symbol_bits == 32u || sc.N > 32896u) {
                return std::make_unique<Regime2AVariant4BCodec>(sc, false);
            }
            return std::make_unique<Regime2AVariant3BCodec>(sc, false);
    }
}

}  // namespace fafft
