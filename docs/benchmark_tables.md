## Benchmarks vs Actual Upstream Leopard (v1 & v2) and Intel ISA-L v2.31.0

> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using identical aligned buffers, `CLOCK_MONOTONIC_RAW` median of 5–7 timed runs (after warmup), and mandatory 5-pattern exact MDS verification before accepting every measurement. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s). Cheetah is compiled **strictly 256-bit AVX2 + VEX GFNI (`-mno-avx512*`)**, while upstream Leopard 2 is shown in **AVX2**, **AVX2+GFNI (256-bit VEX)**, **AVX-512VL (EVEX 256-bit)**, and **Native AUTO (Zen 5)** modes.

### Headline Large-Code (`N > 256`) Benchmark Charts

| Part A | Part B |
| :---: | :---: |
| ![64-Core Large-Code Encode & Burst Decode](charts/headline_large_mt_a_enc_dec.png) | ![64-Core Large-Code Random Erasure Decode](charts/headline_large_mt_b_random_dec.png) |
| ![Single-Core Large-Code Scaling S=4 KiB](charts/headline_large_1t_a_4k.png) | ![Single-Core Large-Code Scaling S=64 KiB](charts/headline_large_1t_b_64k.png) |
| ![Large Object Storage Cold-DRAM Workloads](charts/headline_large_workloads_a_storage.png) | ![Huge 1-4 GiB Archival & AI Checkpoints](charts/headline_large_workloads_b_archival.png) |

### Single-Core (1T) Scaling — `S = 4 KiB`, Rate `K/N = 0.75` (`Enc / Dec` GB/s)

| `N` | `K` | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 12 | **52.60 / 31.21** | 54.71 / 10.11 | 52.72 / 15.16 | 76.79 / 19.23 | 39.83 / 16.28 | 51.35 / 35.56 | **0.68x / 1.62x** |
| 32 | 24 | **31.76 / 15.70** | 31.88 / 7.46 | 35.78 / 9.85 | 43.29 / 12.88 | 35.87 / 8.74 | 18.16 / 11.33 | **0.73x / 1.22x** |
| 64 | 48 | **23.71 / 12.29** | 24.46 / 6.64 | 27.90 / 8.97 | 40.09 / 12.18 | 26.22 / 7.82 | 8.16 / 4.28 | **0.59x / 1.01x** |
| 128 | 96 | **22.84 / 10.88** | 21.71 / 6.11 | 21.40 / 6.52 | 32.54 / 8.13 | 22.08 / 6.63 | 4.24 / 1.49 | **0.70x / 1.34x** |
| 256 | 192 | **19.90 / 10.57** | 16.39 / 4.99 | 17.20 / 6.34 | 20.74 / 6.84 | 16.97 / 5.72 | 1.97 / 0.46 | **0.96x / 1.55x** |
| 512 | 384 | **15.78 / 9.48** | 9.18 / 2.20 | 9.12 / 3.70 | 16.68 / 5.33 | 10.78 / 4.08 | — | **0.95x / 1.78x** |
| 1,024 | 768 | **16.81 / 8.50** | 8.03 / 2.27 | 7.96 / 3.23 | 14.58 / 4.71 | 9.40 / 3.56 | — | **1.15x / 1.81x** |
| 2,048 | 1,536 | **13.06 / 6.79** | 6.64 / 2.11 | 6.65 / 2.76 | 10.17 / 3.92 | 7.92 / 2.60 | — | **1.28x / 1.73x** |
| 4,096 | 3,072 | **11.95 / 4.61** | 5.73 / 1.73 | 5.48 / 2.02 | 9.40 / 3.16 | 5.77 / 2.40 | — | **1.27x / 1.46x** |
| 8,192 | 6,144 | **4.88 / 3.47** | 4.34 / 0.86 | 4.38 / 1.67 | 6.67 / 2.71 | 4.88 / 2.07 | — | **0.73x / 1.28x** |
| 16,384 | 12,288 | **5.36 / 3.35** | 3.75 / 0.64 | 3.37 / 1.51 | 5.19 / 2.08 | 3.81 / 1.62 | — | **1.03x / 1.61x** |
| 32,640 | 24,480 | **3.81 / 2.92** | 2.38 / 0.61 | 2.04 / 1.04 | 3.48 / 1.76 | 2.83 / 1.28 | — | **1.10x / 1.66x** |
| 32,768 | 24,576 | **4.39 / 3.19** | 2.83 / 0.66 | 2.81 / 1.23 | 3.97 / 1.99 | 3.15 / 1.39 | — | **1.11x / 1.61x** |
| 32,896 | 24,672 | **3.82 / 2.57** | 1.89 / 0.44 | 1.88 / 0.93 | 2.74 / 1.45 | 2.41 / 0.91 | — | **1.40x / 1.78x** |
| 49,152 | 36,864 | **3.98 / 2.66** | 1.92 / 0.53 | 1.93 / 0.95 | 2.79 / 1.51 | 2.41 / 1.07 | — | **1.43x / 1.76x** |
| 65,536 | 49,152 | **4.17 / 2.81** | 2.03 / 0.59 | 2.03 / 1.03 | 3.00 / 1.66 | 2.60 / 1.22 | — | **1.39x / 1.70x** |

### Single-Core (1T) Scaling — `S = 64 KiB`, Rate `K/N = 0.75` (`Enc / Dec` GB/s)

| `N` | `K` | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 12 | **46.56 / 34.20** | 49.32 / 9.31 | 56.37 / 20.01 | 79.38 / 24.55 | 39.39 / 21.54 | 34.88 / 35.07 | **0.59x / 1.39x** |
| 32 | 24 | **25.22 / 16.46** | 28.84 / 6.38 | 31.56 / 9.87 | 31.54 / 11.85 | 27.10 / 9.78 | 1.17 / 1.24 | **0.80x / 1.39x** |
| 64 | 48 | **23.44 / 13.50** | 25.33 / 6.41 | 25.11 / 8.36 | 33.46 / 10.13 | 25.14 / 8.39 | 1.12 / 1.41 | **0.70x / 1.33x** |
| 128 | 96 | **25.24 / 12.24** | 19.47 / 5.24 | 19.79 / 6.76 | 27.64 / 7.97 | 20.05 / 7.01 | 0.73 / 0.72 | **0.91x / 1.54x** |
| 256 | 192 | **20.45 / 10.42** | 16.69 / 4.44 | 16.72 / 7.21 | 22.30 / 9.17 | 17.74 / 6.62 | 0.36 / 0.34 | **0.92x / 1.14x** |
| 512 | 384 | **10.66 / 7.64** | 8.20 / 2.31 | 8.32 / 3.78 | 13.01 / 5.17 | 9.85 / 4.03 | — | **0.82x / 1.48x** |
| 1,024 | 768 | **9.80 / 6.12** | 6.66 / 1.43 | 6.35 / 3.14 | 8.88 / 4.44 | 7.08 / 3.14 | — | **1.10x / 1.38x** |
| 2,048 | 1,536 | **6.44 / 4.69** | 4.40 / 1.17 | 5.33 / 2.82 | 7.29 / 4.13 | 4.54 / 2.22 | — | **0.88x / 1.14x** |
| 4,096 | 3,072 | **7.68 / 4.58** | 2.60 / 0.98 | 4.72 / 2.49 | 6.95 / 3.70 | 3.22 / 1.79 | — | **1.10x / 1.24x** |
| 8,192 | 6,144 | **5.94 / 4.08** | 2.31 / 0.92 | 4.15 / 2.19 | 6.18 / 3.27 | 2.78 / 1.58 | — | **0.96x / 1.25x** |
| 16,384 | 12,288 | **6.08 / 3.76** | 2.07 / 0.82 | 2.31 / 1.82 | 3.72 / 2.77 | 2.43 / 1.36 | — | **1.63x / 1.36x** |
| 32,640 | 24,480 | **4.48 / 2.97** | 1.64 / 0.66 | 1.69 / 1.05 | 2.32 / 1.90 | 1.93 / 1.09 | — | **1.94x / 1.56x** |
| 32,768 | 24,576 | **4.29 / 2.98** | 1.66 / 0.66 | 1.76 / 1.07 | 2.48 / 1.95 | 2.01 / 1.13 | — | **1.73x / 1.53x** |
| 32,896 | 24,672 | **3.90 / 2.67** | 1.50 / 0.44 | 1.39 / 0.86 | 2.30 / 1.50 | 1.68 / 0.78 | — | **1.69x / 1.78x** |
| 49,152 | 36,864 | **4.03 / 2.59** | 1.44 / 0.52 | 1.20 / 0.70 | 1.86 / 1.23 | 1.72 / 0.94 | — | **2.17x / 2.10x** |
| 65,536 | 49,152 | **4.27 / 2.83** | 1.53 / 0.60 | 1.13 / 0.75 | 1.77 / 1.32 | 1.88 / 1.05 | — | **2.41x / 2.14x** |

### Multi-Core (64C/128T) Scaling — `S = 64 KiB`, Rate `K/N = 0.75` (`Enc / Dec` GB/s)

| `N` | `K` | Tier | Cheetah AUTO (Engine) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 384 | L3-CCD | **172.27 / 90.30** (Regime2B_TowerLCH_64T) | 31.49 / 16.77 | 34.71 / 56.62 | 67.70 / 71.87 | 30.39 / 63.44 | **2.54x / 1.26x** |
| 1,024 | 768 | L3-Agg | **194.55 / 87.40** (Regime2B_TowerLCH_64T) | 26.07 / 14.91 | 24.95 / 52.89 | 61.87 / 62.78 | 21.98 / 53.29 | **3.14x / 1.39x** |
| 2,048 | 1,536 | L3-Agg | **237.81 / 91.38** (Regime2B_TowerLCH_64T) | 26.00 / 18.60 | 26.00 / 46.77 | 43.51 / 60.31 | 22.27 / 14.30 | **5.47x / 1.52x** |
| 4,096 | 3,072 | L3-Agg | **160.65 / 68.48** (Regime2B_TowerLCH_64T) | 28.78 / 11.43 | 31.62 / 37.63 | 34.41 / 42.43 | 22.48 / 36.00 | **4.67x / 1.61x** |
| 8,192 | 6,144 | DRAM | **72.75 / 54.68** (Regime2B_TowerLCH_64T) | 27.78 / 4.78 | 26.89 / 26.77 | 33.00 / 21.34 | 23.18 / 28.11 | **2.20x / 2.56x** |
| 16,384 | 12,288 | DRAM | **64.67 / 51.41** (Regime2B_TowerLCH_64T) | 14.03 / 2.75 | 13.91 / 11.07 | 15.88 / 10.44 | 11.84 / 10.31 | **4.07x / 4.93x** |
| 32,640 | 24,480 | DRAM | **43.42 / 35.45** (Regime2B_TowerLCH_64T) | 7.51 / 2.34 | 6.77 / 5.50 | 8.33 / 5.68 | 7.35 / 5.78 | **5.22x / 6.25x** |
| 32,768 | 24,576 | DRAM | **56.50 / 36.56** (Regime2B_TowerLCH_64T) | 6.86 / 2.36 | 7.45 / 5.32 | 8.62 / 5.95 | 7.46 / 5.72 | **6.55x / 6.14x** |
| 32,896 | 24,672 | DRAM | **33.07 / 27.57** (Regime2B_TowerLCH_64T) | 4.97 / 1.52 | 4.80 / 2.84 | 6.04 / 3.09 | 5.55 / 3.16 | **5.47x / 8.93x** |
| 49,152 | 36,864 | DRAM | **34.54 / 28.64** (Regime2B_TowerLCH_64T) | 5.07 / 1.86 | 5.18 / 3.65 | 6.16 / 3.93 | 5.78 / 3.91 | **5.61x / 7.28x** |
| 65,536 | 49,152 | DRAM | **34.99 / 29.02** (Regime2B_TowerLCH_64T) | 5.43 / 2.13 | 5.31 / 4.30 | 6.58 / 4.71 | 6.04 / 4.55 | **5.31x / 6.17x** |

### Realistic Workload A — Packet / Video / QUIC FEC (1T, Warm, `Enc / Dec` GB/s)

| Workload | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Leopard 2 (AUTO) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10+4 (1.4KB) | **59.23 / 21.63** | 47.22 / 7.40 | 36.65 / 8.47 | 42.55 / 10.04 | 33.10 / 9.13 | 37.05 / 8.68 | 60.96 / 23.43 | **1.39x / 2.15x** |
| 12+4 (1.4KB) | **52.17 / 22.67** | 46.11 / 7.73 | 39.53 / 8.39 | 43.79 / 9.73 | 35.20 / 8.72 | 45.70 / 9.53 | 62.13 / 27.25 | **1.19x / 2.33x** |
| 16+4 (1.4KB) | **38.66 / 16.79** | 35.97 / 3.70 | 31.25 / 5.71 | 30.09 / 6.79 | 23.50 / 6.51 | 30.50 / 5.78 | 39.15 / 16.26 | **1.28x / 2.47x** |
| 32+8 (1.4KB) | **31.86 / 14.38** | 32.48 / 5.05 | 30.78 / 8.14 | 39.83 / 10.47 | 36.70 / 6.41 | 34.99 / 9.28 | 34.33 / 9.88 | **0.80x / 1.37x** |
| 64+16 (1.4KB) | **16.21 / 8.13** | 19.84 / 3.24 | 18.46 / 6.59 | 28.79 / 9.34 | 19.56 / 5.12 | 20.21 / 7.23 | 10.27 / 1.79 | **0.56x / 0.87x** |
| 128+32 (1.4KB) | **23.46 / 10.53** | 19.58 / 3.99 | 19.48 / 5.73 | 33.59 / 6.51 | 22.31 / 5.69 | 21.24 / 5.63 | 8.66 / 0.81 | **0.70x / 1.62x** |
| 200+50 (1.4KB) | **5.15 / 4.91** | 8.30 / 0.85 | 9.19 / 3.35 | 14.76 / 4.23 | 10.75 / 3.53 | 9.22 / 3.36 | 4.77 / 0.36 | **0.35x / 1.16x** |
| 1000+250 (1.4KB) | **14.79 / 7.78** | 8.00 / 1.49 | 7.74 / 2.82 | 12.74 / 3.76 | 8.88 / 2.87 | 7.97 / 2.89 | — | **1.16x / 2.07x** |
| 192+64 (4KB) | **18.71 / 10.31** | 17.62 / 5.04 | 18.08 / 6.55 | 24.91 / 8.40 | 18.59 / 5.58 | 17.74 / 6.44 | 2.00 / 0.47 | **0.75x / 1.23x** |
| 1000+250 (4KB) | **16.32 / 7.92** | 7.82 / 1.82 | 7.42 / 3.04 | 13.32 / 4.81 | 8.98 / 3.47 | 7.59 / 2.87 | — | **1.23x / 1.65x** |

### Realistic Workload B — Distributed Object Storage / Ceph / S3 (MT, Cold DRAM `>= 512 MiB` Slab, `Enc / Dec` GB/s)

| Workload | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Leopard 2 (AUTO) | ISA-L (GFNI) | Cheetah vs Leo2-GFNI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10+4 (64KB) | **17.13 / 20.31** | 54.24 / 16.72 | 59.22 / 26.79 | 58.43 / 34.08 | 25.67 / 32.77 | 57.25 / 26.86 | 36.95 / 36.82 | **0.29x / 0.60x** |
| 16+4 (64KB) | **17.97 / 24.08** | 34.69 / 22.79 | 49.86 / 32.67 | 53.12 / 35.42 | 38.35 / 33.67 | 51.83 / 31.00 | 51.99 / 40.73 | **0.34x / 0.68x** |
| 64+16 (64KB) | **67.02 / 52.74** | 31.19 / 19.39 | 34.11 / 48.20 | 41.50 / 59.69 | 33.12 / 51.15 | 33.64 / 53.02 | 31.54 / 27.53 | **1.61x / 0.88x** |
| 256+64 (64KB) | **93.81 / 85.68** | 29.72 / 14.00 | 29.51 / 52.37 | 34.88 / 53.68 | 29.20 / 53.90 | 31.35 / 50.52 | — | **2.69x / 1.60x** |
| 1024+256 (64KB) | **84.12 / 80.30** | 34.20 / 16.33 | 30.68 / 46.98 | 39.29 / 55.93 | 33.25 / 49.99 | 34.40 / 47.15 | — | **2.14x / 1.44x** |
| 4096+1024 (64KB) | **88.98 / 63.58** | 35.52 / 4.57 | 34.72 / 36.56 | 41.24 / 45.04 | 32.02 / 38.26 | 34.30 / 36.55 | — | **2.16x / 1.41x** |
| 16+4 (256KB) | **73.22 / 72.36** | 83.36 / 45.03 | 83.13 / 59.95 | 85.93 / 75.50 | 86.73 / 64.35 | 81.65 / 61.20 | 81.56 / 79.42 | **0.85x / 0.96x** |
| 64+16 (256KB) | **82.48 / 74.15** | 71.96 / 37.53 | 71.99 / 84.08 | 74.20 / 91.59 | 67.22 / 82.20 | 71.32 / 83.26 | 66.59 / 60.05 | **1.11x / 0.81x** |
| 256+64 (256KB) | **88.08 / 83.85** | 51.08 / 24.72 | 56.60 / 69.14 | 69.81 / 80.68 | 61.19 / 73.99 | 60.75 / 60.91 | — | **1.26x / 1.04x** |
| 16+4 (1MB) | **79.03 / 73.71** | 83.62 / 61.24 | 86.27 / 65.45 | 87.46 / 74.31 | 107.72 / 68.27 | 86.10 / 66.95 | 89.34 / 100.22 | **0.90x / 0.99x** |
| 64+16 (1MB) | **71.57 / 62.77** | 74.90 / 36.68 | 80.95 / 87.42 | 80.33 / 89.44 | 82.10 / 84.13 | 82.21 / 77.60 | 60.79 / 61.16 | **0.89x / 0.70x** |

### Realistic Workload C — Huge Archival / AI Checkpoints (MT, 1–4 GiB True DRAM, `S = 64 KiB`, `Enc / Dec` GB/s)

| Workload | Cheetah AUTO (256b GFNI) | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 12288+4096 (1GB) | **64.67 / 51.41** | 14.03 / 2.75 | 13.91 / 11.07 | 15.88 / 10.44 | 11.84 / 10.31 | **4.07x / 4.93x** |
| 24480+8160 (2GB) | **43.42 / 35.45** | 7.51 / 2.34 | 6.77 / 5.50 | 8.33 / 5.68 | 7.35 / 5.78 | **5.22x / 6.25x** |
| 24576+8192 (2GB) | **56.50 / 36.56** | 6.86 / 2.36 | 7.45 / 5.32 | 8.62 / 5.95 | 7.46 / 5.72 | **6.55x / 6.14x** |
| 24672+8224 (2GB Hasse) | **33.07 / 27.57** | 4.97 / 1.52 | 4.80 / 2.84 | 6.04 / 3.09 | 5.55 / 3.16 | **5.47x / 8.93x** |
| 36864+12288 (3GB) | **34.54 / 28.64** | 5.07 / 1.86 | 5.18 / 3.65 | 6.16 / 3.93 | 5.78 / 3.91 | **5.61x / 7.28x** |
| 49152+16384 (4GB) | **34.99 / 29.02** | 5.43 / 2.13 | 5.31 / 4.30 | 6.58 / 4.71 | 6.04 / 4.55 | **5.31x / 6.17x** |
| 16448+16448 (2GB 50%) | **20.59 / 17.55** | 2.34 / 1.00 | 2.34 / 5.98 | 3.12 / 6.05 | 2.93 / 5.02 | **6.61x / 2.90x** |

### Small-Codeword (`N <= 256`) Charts & Where Leopard 2 Is Faster

![Small-Code Single-Core Scaling vs Leopard & ISA-L](charts/small_1t_vs_leopard.png)
![Small-Code Realistic Workloads vs Leopard & ISA-L](charts/small_workloads_vs_leopard.png)

Cheetah's primary engineering focus is large-codeword (`N > 256`), multi-core, and DRAM-resident Reed-Solomon erasure coding. Across our apples-to-apples benchmark suite, upstream **Leopard 2** (particularly its hand-specialized 256-bit `GFNI` backend) outperforms Cheetah in the following regimes (exact verified numbers from `results/vs_actual_leopard.csv`):

1. **Small-codeword `GF(2^8)` regime (`N <= 256`):** Leopard 2's hand-specialized `GF(2^8)` butterfly kernels (`T2/T8/T16/T32`) outperform Cheetah by `1.1x–3.5x` on many small-`N` sizes (especially 1T encode and cold-DRAM small-stripe storage). Representative single-backend examples:
   - `64+16` (`S=1408 B`, warm, 1T): Cheetah `16.2/8.1` vs Leo2-GFNI `28.8/9.3 GB/s`
   - `200+50` (`S=1408 B`, warm, 1T): Cheetah `5.2/4.9` vs Leo2-GFNI `14.8/4.2 GB/s`
   - `10+4` (`S=64 KiB`, cold, MT): Cheetah `17.1/20.3` vs Leo2-GFNI `58.4/34.1 GB/s`; Leo2-AVX2 `59.2/26.8 GB/s`
   - `16+4` (`S=64 KiB`, cold, MT): Cheetah `18.0/24.1` vs Leo2-GFNI `53.1/35.4 GB/s`
   - `64+16` (`S=64 KiB`, cold, MT): Cheetah `67.0/52.7` vs Leo2-GFNI `41.5/59.7 GB/s`
   - `12+4` (`S=64 KiB`, warm, 1T): Cheetah `46.6/34.2` vs Leo2-GFNI `79.4/24.5 GB/s`
2. **Single-core (`1T`) Encode in the mid-size `N = 320..8,192` band:** Leopard 2 (`leopard2_gfni`) edges out Cheetah on `1T` encode by `1.04x–1.49x` while Cheetah wins **all warm `scaling_a` decode cells** across the same band and wins both `1T` encode & decode for `N >= 16,384..65,536` (and multi-core across the board):
   - `256+64` (`S=64 KiB`, cold, 1T): Leo2-GFNI enc `12.19` vs Cheetah `11.28 GB/s` (**1.08x**; Cheetah still wins decode `6.02` vs `5.97 GB/s`)
   - `384+128` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `16.68` vs Cheetah `15.78 GB/s` (**1.06x**; Cheetah still wins decode `9.48` vs `5.33 GB/s`)
   - `6144+2048` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `6.67` vs Cheetah `4.88 GB/s` (**1.37x**; Cheetah still wins decode `3.47` vs `2.71 GB/s`)
   - `2048+2048` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `7.48` vs Cheetah `5.03 GB/s` (**1.49x**; Cheetah still wins decode `5.00` vs `4.83 GB/s`)
   - `4096+4096` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `5.90` vs Cheetah `4.69 GB/s` (**1.26x**; Cheetah still wins decode `4.76` vs `3.43 GB/s`)
   - `384+128` (`S=64 KiB`, warm, 1T): Leo2-GFNI enc `13.01` vs Cheetah `10.66 GB/s` (**1.22x**; Cheetah still wins decode `7.64` vs `5.17 GB/s`)
3. **Other isolated `N > 256` cells where Leopard 2 is faster:**
   - `1024+256` (`S=64 KiB`, cold, 1T): Cheetah `8.9/4.4` vs Leo2-GFNI `8.6/4.7 GB/s`
   - **Planned / random decode exceptions (`N > 256`):**
     - `1024+256` (`S=64 KiB`, cold, 1T) random decode: Leo2 `3.1` vs Cheetah `2.8 GB/s`
     - `256+64` (`S=256 KiB`, cold, MT) planned `decode_with_plan()`: Leo2 `89.9` vs Cheetah `74.1 GB/s` (Cheetah enc `88.1` / dec `83.9` / rand `66.0` GB/s)
     - `2048+2048` (`S=4 KiB`, warm, 1T) planned `decode_with_plan()`: Leo2 `5.4` vs Cheetah `5.0 GB/s` (Cheetah enc `5.0` / dec `5.0` / rand `1.6` GB/s)
     - `2048+2048` (`S=4 KiB`, warm, 1T) random decode: Leo2 `1.6` vs Cheetah `1.6 GB/s`
     - `16448+16448` (`S=4 KiB`, warm, MT) planned `decode_with_plan()`: Leo2 `12.4` vs Cheetah `3.2 GB/s` (Cheetah enc `43.0` / dec `23.3` / rand `10.8` GB/s)
