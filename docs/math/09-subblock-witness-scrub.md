# Chapter 9 — Sub-Block Witness Scrubbing & Beyond $`\lfloor R/2 \rfloor`$ Silent Bit-Rot Bounds

> Part of **[Cheetah-RS Mathematical Reference](../../math_details.md)** · Previous: **[Ch. 8 — References & Lean Formalization](08-references.md)** · Lean 4 Proofs: **[proofs/subblock_witness_bounds/](../../proofs/subblock_witness_bounds/README.md)** (`6` Zero-Mathlib `Init`-only theorems)

---

## 9.1 Motivation: Breaking the Classical $`\lfloor R/2 \rfloor`$ Unknown-Error Barrier

Over an $`(N, K)`$ Maximum Distance Separable (`MDS`) code with $`N = K + R`$ shards and minimum Hamming distance $`d_{\min} = R + 1`$, whole-shard errors-and-erasures decoding ([Ch. 6](06-shard-ec-syndromes.md)–[Ch. 7](07-shard-ec-solvers-and-repair.md)) corrects $`e`$ unknown corrupted shards and $`s`$ known erasures whenever $`2e + s \le R`$ (so $`e \le \lfloor R/2 \rfloor`$ when $`s = 0`$: at most `2` drives in `10+4`, `3` in `10+6`, `4` in `32+8`, and `8` in `64+16`). Furthermore, whole-shard repair rewrites an entire $`S`$-byte shard (`16–64 MiB`) even when a single `4 KiB` NVMe LBA sector experienced silent bit-rot.

`Cheetah-RS v3.1` (`CHEETAH_2.1`, [`include/cheetah/scrub.h`](../../include/cheetah/scrub.h)) partitions each $`S`$-byte shard into $`M = S / B`$ sub-blocks of width $`B = 2^q \in [64,\, 2^{31}]`$ bytes (default $`B = 4{,}096\text{ B}`$, aligned to Cheetah's lane granularity $`g \in \{1, 2, 4\}\text{ B}`$) and provides two complementary sub-block scrub modes via `cheetah_plan_scrub_extents`:

| Scrub Mode | Extra Metadata | Guaranteed Silent Bit-Rot Radius | Single-Sector NVMe Rewrite Wear (`64 MiB` Shard) |
| :--- | :--- | :--- | :--- |
| **Whole-Shard BDD (`cheetah_plan_correct`)** | `0.000%` (`0 B`) | $`e \le \lfloor R/2 \rfloor`$ unknown shards | $`64\text{ MiB}`$ ($`1\times`$) |
| **Mode A: `128`-Bit Sub-Block Witness (`tags_inout != NULL`)** | **`0.3906%`** (`16 B / 4 KiB`, native NVMe `4096+16 B`) | **$`e_{\mathrm{data}} + e_{\mathrm{tag}} \le R`$ (`2`$`\times \lfloor R/2 \rfloor`$ on even $`R`$)** | **`4,096 B` (`0 B` tag write on intact tag; `16 B` tag-only rewrite on tag rot)** |
| **Mode B: `0%`-Tag Cross-LBA Fallback (`tags_inout == NULL`)** | **`0.000%`** (`0 B`) | Scattered $`\le R - 1`$ drives parity-verified by default (opt-in $`\le R`$ stationary) + $`\le \lfloor R/2 \rfloor`$ per-LBA BDD | **`4,096 B` ($`16{,}384\times`$ less wear)** |

---

## 9.2 Cross-ISA Bit-Exact Domain-Separated `AES128-MMO` Witness ($`W_{j,b}`$)

Let $`\mathrm{AESENC}(x, k)`$ denote one standard FIPS-197 Rijndael encryption round (`SubBytes` $`\to`$ `ShiftRows` $`\to`$ `MixColumns` over $`\mathbb{F}_2[z]/(z^8 + z^4 + z^3 + z + 1)`$ $`\to`$ `AddRoundKey` $`\oplus k`$). Across all supported CPU architectures, `cheetah_plan_witness_generate` evaluates the **exact same algebraic round function**:

- **`AVX-512 + VAES`** (`scrub_kernels_vaes.cpp`): `_mm512_aesenc_epi128` across `4` sub-blocks $`\times`$ `4` lanes = `16` parallel `128`-bit lanes per instruction;
- **`x86-64 SSE2 + AES-NI`** (`scrub_kernels_aesni.cpp`): `_mm_aesenc_si128` across `2` interleaved sub-blocks (`8` pipelined `128`-bit accumulators);
- **`ARMv8.0-A + FEAT_AES`** (`scrub_kernels_arm64_aes.cpp`): `veorq_u8(vaesmcq_u8(vaeseq_u8(x, 0)), k)` across `2` interleaved sub-blocks (`8` pipelined `128`-bit accumulators), cancelling `AESE`'s pre-XOR with `0` so the round equals x86 `AESENC` bit-for-bit;
- **Portable Baseline Scalar** (`src/cheetah_scrub.cpp`): explicit column-major S-Box + `aes_xtime` `MixColumns` + round-key XOR.

### Domain Separation & 4-Lane Matyas–Meyer–Oseas (`MMO`) Schedule

Fix a `64`-bit stripe identifier $`\mathrm{id}`$, shard index $`j \in \{0, \dots, N-1\}`$, sub-block index $`b \in \{0, \dots, M-1\}`$, sub-block byte width $`B \le 2^{31}`$ (a multiple of `64 B`), and four fixed nothing-up-my-sleeve `128`-bit round keys $`K_0, K_1, K_2, K_3`$ (`kWitnessRk[0..3]`). For each lane $`\ell \in \{0, 1, 2, 3\}`$, define the `128`-bit little-endian domain tuple $`D_\ell(\mathrm{id}, j, b, B) = (\mathrm{lo}_\ell, \mathrm{hi}_\ell)`$:

```math
\begin{aligned}
\mathrm{lo}_\ell &= \mathrm{id} \;\oplus\; (j \cdot \mathtt{0x9E3779B97F4A7C15}) \;\oplus\; (\ell \cdot \mathtt{0xD1B54A32D192ED03}) \pmod{2^{64}}, \\
\mathrm{hi}_\ell &= b \;\oplus\; (B \ll 32) \;\oplus\; ((\ell \oplus 5) \cdot \mathtt{0x94D049BB133111EB}) \pmod{2^{64}}.
\end{aligned}
```

Initialize the four `128`-bit lane accumulators via two full AES rounds:

```math
a_\ell^{(0)} = \mathrm{AESENC}\!\big(\mathrm{AESENC}(D_\ell(\mathrm{id}, j, b, B),\; K_0),\; K_1\big) \qquad (\ell \in \{0, 1, 2, 3\}).
```

Partition the $`B`$-byte sub-block $`X_{j,b}`$ into $`T = B / 64`$ cache lines of four `16 B` blocks $`(m_{t,0}, m_{t,1}, m_{t,2}, m_{t,3})`$ ($`0 \le t \lt T`$). Each step applies a 2-round MMO feed-forward compression (preventing invertibility across message blocks):

```math
a_\ell^{(t+1)} = \mathrm{AESENC}\!\Big(\mathrm{AESENC}\!\big(a_\ell^{(t)} \oplus m_{t,\ell},\; K_1\big),\; K_2\Big) \;\oplus\; m_{t,\ell} \qquad (0 \le t \lt T,\; \ell \in \{0, 1, 2, 3\}).
```

Finally, fold the four lane accumulators $`a_0^{(T)}, a_1^{(T)}, a_2^{(T)}, a_3^{(T)}`$ via a non-commutative 2-level AES tree into the `16 B` tag $`W_{j,b}(X_{j,b}) \in \{0,1\}^{128}`$:

```math
\begin{aligned}
f_{01} &= \mathrm{AESENC}(a_0^{(T)}, K_2) \;\oplus\; \mathrm{AESENC}(a_1^{(T)}, K_3), \\
f_{23} &= \mathrm{AESENC}(a_2^{(T)}, K_3) \;\oplus\; \mathrm{AESENC}(a_3^{(T)}, K_0), \\
W_{j,b}(X_{j,b}) &= \mathrm{AESENC}\!\big(\mathrm{AESENC}(f_{01}, K_1) \oplus f_{23},\; K_2\big) \;\oplus\; f_{01} \;\oplus\; f_{23}.
\end{aligned}
```

Because $`(\mathrm{id}, j, b, B, \ell)`$ is mixed through two full AES diffusion rounds prior to absorbing $`m_{0,\ell}`$, valid sub-blocks transplanted from another stripe ($`\mathrm{id}' \ne \mathrm{id}`$), another drive ($`j' \ne j`$), or another LBA offset ($`b' \ne b`$, e.g. torn/misdirected NVMe writes) mismatch $`W_{j,b}`$ with probability $`1 - 2^{-128}`$.

---

## 9.3 Mode A Theorems: Beyond $`\lfloor R/2 \rfloor`$ Unique Recovery, Post-Decode Authentication & Singleton Converse

Fix a single sub-block LBA $`b \in \{0, \dots, M-1\}`$ across the $`N = K + R`$ shards. Because every Cheetah linear MDS code acts lane-wise in lockstep across bytes, the true sub-block tuple $`c = (c_0, \dots, c_{N-1}) \in \Sigma^N`$ ($`\Sigma = \{0,1\}^{8B}`$) belongs to an $`(N, K)`$ MDS code $`\mathcal{C} \subseteq \Sigma^N`$ of minimum Hamming distance $`d_{\min} = R + 1`$. Let $`(\tilde{x}_0, \dots, \tilde{x}_{N-1})`$ and $`(\tilde{\tau}_0, \dots, \tilde{\tau}_{N-1})`$ denote the observed sub-blocks and observed `128`-bit witness tags on disk, and define:

```math
E_{\mathrm{data}} = \{j : \tilde{x}_j \ne c_j\}, \qquad
E_{\mathrm{tag}} = \{j : \tilde{\tau}_j \ne W_{j,b}(c_j)\}, \qquad
\mathrm{Flagged} = \{j : \tilde{\tau}_j \ne W_{j,b}(\tilde{x}_j)\}.
```

Say **witness soundness** holds on LBA $`b`$ when no corrupted data sub-block collides with its observed `128`-bit tag ($`\forall j \in E_{\mathrm{data}},\; \tilde{\tau}_j \ne W_{j,b}(\tilde{x}_j)`$; under the `128`-bit random-oracle witness model, false collision probability is at most $`\lvert E_{\mathrm{data}}\rvert \cdot 2^{-128} \le N \cdot 2^{-128}`$).

### Theorem 9.1 (Beyond $`\lfloor R/2 \rfloor`$ Sub-Block Witness Unique Recovery — Lean: `mds_subblock_witness_unique_recovery`)

Suppose $`\mathcal{C}`$ is an $`(N, K)`$ MDS code ($`N = K + R`$), $`c \in \mathcal{C}`$, witness soundness holds on LBA $`b`$, and $`\lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert \le R`$. Then:
1. $`\lvert\mathrm{Flagged}\rvert \le R`$; and
2. Every reconstructed codeword $`c_{\mathrm{rec}} \in \mathcal{C}`$ agreeing with $`\tilde{x}`$ outside $`\mathrm{Flagged}`$ ($`\forall j \notin \mathrm{Flagged},\; c_{\mathrm{rec}, j} = \tilde{x}_j`$) satisfies $`c_{\mathrm{rec}} = c`$ identically across all $`N`$ shards.

**Proof & Fail-Closed Torn-Write Authentication.** For any $`j \in \mathrm{Flagged}`$, either $`\tilde{x}_j \ne c_j`$ (so $`j \in E_{\mathrm{data}}`$) or $`\tilde{x}_j = c_j`$ (in which case $`\tilde{\tau}_j \ne W_{j,b}(\tilde{x}_j) = W_{j,b}(c_j)`$, so $`j \in E_{\mathrm{tag}}`$). Hence $`\mathrm{Flagged} \subseteq E_{\mathrm{data}} \cup E_{\mathrm{tag}}`$, giving $`\lvert\mathrm{Flagged}\rvert \le \lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert \le R`$. Next, for every $`j \notin \mathrm{Flagged}`$, witness soundness implies $`\tilde{x}_j = c_j`$, while erasure reconstruction ensures $`c_{\mathrm{rec}, j} = \tilde{x}_j`$; thus $`\{j : c_{\mathrm{rec}, j} \ne c_j\} \subseteq \mathrm{Flagged}`$ has size $`\le R \lt d_{\min} = R + 1`$, forcing $`c_{\mathrm{rec}} = c`$. Furthermore, before committing any write, `cheetah_plan_scrub_extents` stages all $`N`$ slots (`RecoverAllErased`) and verifies:
- When $`\lvert\mathrm{Flagged}\rvert \lt R`$: `execute_plan_verify` checks the $`R - \lvert\mathrm{Flagged}\rvert \ge 1`$ spare MDS parity equations, catching any witness-consistent torn/lost write $`(D_u', W_{u,b}(D_u'))`$ on an unflagged drive $`u \notin \mathrm{Flagged}`$ with `0` false writes;
- When $`\lvert\mathrm{Flagged}\rvert = R`$: $`R \le \lvert E_{\mathrm{data}} \cup E_{\mathrm{tag}}\rvert = \lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert - \lvert E_{\mathrm{data}} \cap E_{\mathrm{tag}}\rvert \le R - \lvert E_{\mathrm{data}} \cap E_{\mathrm{tag}}\rvert`$ forces $`E_{\mathrm{data}} \cap E_{\mathrm{tag}} = \emptyset`$, so every $`j \in \mathrm{Flagged}`$ satisfies either $`c_{\mathrm{rec}, j} = \tilde{x}_j`$ (tag-only rot) or $`W_{j,b}(c_{\mathrm{rec}, j}) = \tilde{\tau}_j`$ (intact `128`-bit stored tag authenticating the decoded data), rejecting unverified torn writes unless `CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION` is explicitly requested. $`\square`$

### Theorem 9.2 (Tag-Only Bit-Rot Zero-Data-Rewrite & Intact-Tag Zero-Tag-Rewrite — Lean: `mds_tag_only_rot_zero_data_rewrite`)

Suppose $`\lvert\mathrm{Flagged}\rvert \le R`$, witness soundness holds, and `cheetah_plan_verify` confirms that the untouched sub-blocks already satisfy all $`R`$ parity checks ($`\tilde{x} \in \mathcal{C}`$). Then $`\tilde{x} = c`$ identically ($`\lvert E_{\mathrm{data}}\rvert = 0`$), requiring **`0 B` of shard data rewrite** (only the $`\lvert\mathrm{Flagged}\rvert`$ corrupted `16 B` tags are regenerated).

**Proof.** By witness soundness, $`E_{\mathrm{data}} \subseteq \mathrm{Flagged}`$, so $`\lvert\{j : \tilde{x}_j \ne c_j\}\rvert \le \lvert\mathrm{Flagged}\rvert \le R`$. Because both $`\tilde{x} \in \mathcal{C}`$ (verified across all $`R`$ parity equations) and $`c \in \mathcal{C}`$, MDS minimum distance $`d_{\min} = R + 1`$ forces $`\tilde{x} = c`$. Symmetrically, on mixed or data-only rot ($`\lvert E_{\mathrm{data}}\rvert \ge 1`$, $`\lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert \le R`$), `cheetah_plan_scrub_extents` rewrites shard $`j`$ iff $`c_{\mathrm{rec}, j} \ne \tilde{x}_j`$ and rewrites `tags_inout[j]` iff $`W_{j,b}(c_{\mathrm{rec}, j}) \ne \tilde{\tau}_j`$, guaranteeing `0 B` data wear on tag-only-corrupted shards and `0 B` metadata wear on data-corrupted shards whose stored `16 B` tags are intact. $`\square`$

### Theorem 9.3 (Sharp Singleton Converse at $`\lvert\mathrm{Flagged}\rvert = R + 1`$ — Lean: `mds_singleton_over_radius_ambiguity`)

For every $`(K + 1 + R, K + 1)`$ MDS code $`\mathcal{C}`$ over an alphabet $`\Sigma`$ with at least two distinct symbols $`s_0 \ne s_1`$ and **every** flagged set $`\mathrm{Flagged} \subseteq \{0, \dots, K + R\}`$ of size $`\lvert\mathrm{Flagged}\rvert = R + 1`$, there exist two distinct valid codewords $`c^{(0)} \ne c^{(1)} \in \mathcal{C}`$ that agree on every unflagged shard ($`\forall j \notin \mathrm{Flagged},\; c^{(0)}_j = c^{(1)}_j`$).

**Proof.** Since $`\lvert\mathrm{Flagged}\rvert = R + 1 \ge 1`$, choose $`j^* \in \mathrm{Flagged}`$ and set $`\mathrm{Erased} = \mathrm{Flagged} \setminus \{j^*\}`$, so $`\lvert\mathrm{Erased}\rvert = R`$. Define two target vectors $`t^{(0)}, t^{(1)} \in \Sigma^{K+1+R}`$ by $`t^{(0)}_j = s_0`$ for all $`j`$, and $`t^{(1)}_{j^*} = s_1`$, $`t^{(1)}_j = s_0`$ for $`j \ne j^*`$. By MDS $`R`$-erasure solvability on the $`K + 1`$ un-erased coordinates $`\{0, \dots, K+R\} \setminus \mathrm{Erased}`$, there exist $`c^{(0)}, c^{(1)} \in \mathcal{C}`$ matching $`t^{(0)}`$ and $`t^{(1)}`$ outside $`\mathrm{Erased}`$. Because $`j^* \notin \mathrm{Erased}`$, $`c^{(0)}_{j^*} = s_0 \ne s_1 = c^{(1)}_{j^*}`$; and for every $`j \notin \mathrm{Flagged}`$, both $`j \notin \mathrm{Erased}`$ and $`j \ne j^*`$ hold, yielding $`c^{(0)}_j = s_0 = c^{(1)}_j`$. Thus no decoder can distinguish $`c^{(0)}`$ from $`c^{(1)}`$ from the unflagged shards and MDS parity equations alone, justifying fail-closed `CHEETAH_UNCORRECTABLE` refusal (`0` false writes) whenever $`\lvert\mathrm{Flagged}\rvert \ge R + 1`$. $`\square`$

---

## 9.4 Mode B (`0.000%`-Tag Fallback): Cross-LBA Suspect-to-Erasure Promotion

When legacy stripes carry no `16 B` sub-block witness tags (`tags_inout == NULL`), `cheetah_plan_scrub_extents` exploits sub-block spatial sparsity across the $`M = S / B`$ LBAs in two passes:

1. **Pass 1 (Sub-LBA Verify & Bounded-Distance Localization):** Each LBA $`b \in \{0, \dots, M-1\}`$ is checked via `execute_plan_verify`. Clean LBAs increment `blocks_verified_clean`. Dirty LBAs run read-only sub-block localization (`execute_plan_correct` with `locate_only = true`); whenever $`1 \le e_b \le \lfloor R/2 \rfloor`$ and post-repair parity verification succeeds across all $`R`$ parity rows, in-scope corrupted sub-blocks are healed in place and culprit indices are merged into the stripe-wide suspect mask $`\mathcal{S} \subseteq \{0, \dots, N-1\}`$ (as with any tagless MDS syndrome decoder, single-LBA corruptions with $`e_b \gt \lfloor R/2 \rfloor`$ that land within distance $`\lfloor R/2 \rfloor`$ of another codeword resolve to that codeword). Unlocated multi-hit LBAs ($`e_b \gt \lfloor R/2 \rfloor`$) are queued for Pass 2.
2. **Pass 2 (Cross-LBA Suspect-to-Erasure Promotion — Lean: `cross_lba_promotion_soundness`):** By default, Pass 2 promotes $`\mathcal{S}`$ when $`1 \le \lvert\mathcal{S}\rvert \le R - 1`$, leaving $`R - \lvert\mathcal{S}\rvert \ge 1`$ spare parity checks so `execute_plan_verify` genuinely verifies every promoted LBA and rejects corruptions outside $`\mathcal{S}`$ with `0` false writes. Callers under a stationary-drive fault model ($`E_b \subseteq \mathcal{S}`$) may opt into $`\lvert\mathcal{S}\rvert = R`$ promotion via `CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION`, where $`\{j : c_{\mathrm{rec}, j} \ne c^{(b)}_j\} \subseteq \mathcal{S}`$ has size $`\le R`$ and MDS uniqueness guarantees $`c_{\mathrm{rec}} = c^{(b)}`$ whenever $`E_b \subseteq \mathcal{S}`$.

---

## 9.5 Zero-Mathlib Lean 4 Formalization (`proofs/subblock_witness_bounds`)

All six theorems below are machine-checked from first principles in Lean 4 (`v4.35.0-rc2`, `Init`-only, `0` `sorry`, `0` custom axioms, `0` `native_decide` / `Lean.ofReduceBool`) and audited at compile time by [`AxiomAudit.lean`](../../proofs/subblock_witness_bounds/AxiomAudit.lean):

| Lean 4 Theorem (`SubBlockWitnessBounds.*`) | Mathematical Statement | Code Counterpart (`src/cheetah_scrub.cpp`) |
| :--- | :--- | :--- |
| `mds_subblock_witness_unique_recovery` | Theorem 9.1: $`\lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert \le R \implies \lvert\mathrm{Flagged}\rvert \le R \land c_{\mathrm{rec}} = c`$. | Mode A verified erasure promotion (`tags_inout != NULL`) |
| `mds_tag_only_rot_zero_data_rewrite` | Theorem 9.2: $`\lvert\mathrm{Flagged}\rvert \le R \land \tilde{x} \in \mathcal{C} \implies \tilde{x} = c \land \lvert E_{\mathrm{data}}\rvert = 0`$. | Mode A `valid != 0` tag-only `0 B` data short-circuit |
| `mds_singleton_over_radius_ambiguity` | Theorem 9.3: $`\forall \lvert\mathrm{Flagged}\rvert = R + 1`$, $`\exists c^{(0)} \ne c^{(1)} \in \mathcal{C}`$ agreeing outside $`\mathrm{Flagged}`$. | `n_bad > R` fail-closed refusal |
| `cross_lba_promotion_soundness` | Section 9.4: $`\lvert\mathcal{S}\rvert \le R \land E_b \subseteq \mathcal{S} \implies c_{\mathrm{rec}} = c^{(b)}`$. | Mode B Pass 2 Cross-LBA erasure promotion |
| `witness_radius_doubles_bdd_and_wear_bounds` | $`2\lfloor R/2 \rfloor \le R`$ (exact $`2m`$ on even $`R=2m`$, $`2m \lt 2m+1`$ on odd $`R`$), $`16/4096 \lt 0.5\%`$, $`4{,}080\times`$ / $`16{,}320\times`$ wear reduction. | `CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES` (`4096 + 16 B`) |
| `nonvacuous_parity_mds_witness_instantiation` | Constructive $`(K + 1, K)`$ XOR-parity `IsMDSCode K 1` proof for all $`K \in \mathbb{N}`$ ($`\lfloor 1/2 \rfloor = 0 \to e = 1`$). | `R = 1` RAID-5 single-parity witness healing |
