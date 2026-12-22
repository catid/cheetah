// Live Node.js V8 Zero-Import ABI, Bit-Exact Parity & SIMD128 vs Scalar Benchmark Suite for Cheetah-RS.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import {
  CHEETAH_CORRECT_FLAGS,
  CHEETAH_ENGINE,
  CHEETAH_ISA,
  CHEETAH_RECOVER_FLAGS,
  loadCheetahWasm,
} from "./cheetah.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

function resolveWasmDir() {
  const cands = [
    process.env.CHEETAH_WASM_DIR,
    path.join(REPO_ROOT, "build-wasm/dist"),
    __dirname,
  ].filter(Boolean);
  for (const d of cands) {
    if (
      fs.existsSync(path.join(d, "cheetah_simd128.wasm")) &&
      fs.existsSync(path.join(d, "cheetah_scalar.wasm"))
    ) {
      return d;
    }
  }
  throw new Error(
    "Could not locate cheetah_simd128.wasm & cheetah_scalar.wasm; run scripts/build_wasm.sh or set CHEETAH_WASM_DIR"
  );
}

function xorshift32(seed) {
  let x = seed >>> 0 || 0x9e3779b9;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return x >>> 0;
  };
}

function fillRandom(buf, rng) {
  for (let i = 0; i < buf.length; i++) {
    buf[i] = rng() & 0xff;
  }
}

function assertBytesEqual(a, b, label) {
  assert.equal(a.byteLength, b.byteLength, `${label}: length mismatch`);
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) {
      throw new Error(`${label}: mismatch at byte ${i}: 0x${a[i].toString(16)} vs 0x${b[i].toString(16)}`);
    }
  }
}

function verifyEngineParity(simdMod, scalarMod, cfg) {
  const rng = xorshift32(cfg.seed);
  const sSimd = simdMod.createStripe(cfg.K, cfg.R, cfg.S, {
    engine: cfg.engine,
    cpuIsa: CHEETAH_ISA.WASM_SIMD128,
  });
  const sScal = scalarMod.createStripe(cfg.K, cfg.R, cfg.S, {
    engine: cfg.engine,
    cpuIsa: CHEETAH_ISA.SCALAR,
  });

  try {
    assert.equal(sSimd.isa, CHEETAH_ISA.WASM_SIMD128);
    assert.equal(sScal.isa, CHEETAH_ISA.SCALAR);
    assert.equal(sSimd.engine, sScal.engine);

    const N = cfg.K + cfg.R;
  const orig = new Array(N);
    for (let i = 0; i < cfg.K; i++) {
      const sh = new Uint8Array(cfg.S);
      fillRandom(sh, rng);
      orig[i] = sh;
      sSimd.shardView(i).set(sh);
      sScal.shardView(i).set(sh);
    }

    // 1. Encode & verify bit-exact parity across all R recovery shards
    sSimd.encode();
    sScal.encode();
    assert.equal(sSimd.verify(), true);
    assert.equal(sScal.verify(), true);
    for (let r = 0; r < cfg.R; r++) {
      const pA = sSimd.shardView(cfg.K + r);
      const pB = sScal.shardView(cfg.K + r);
      assertBytesEqual(pA, pB, `${cfg.label} parity[${r}]`);
      orig[cfg.K + r] = pA.slice();
    }

    // 2. Full R-shard erasure recovery (mix of data + parity erasures)
    const erased = [];
    for (let e = 0; e < cfg.R; e++) {
      const idx = (e * 7 + 2) % N;
      if (!erased.includes(idx)) erased.push(idx);
    }
    const maskA = sSimd.erasedMaskView();
    const maskB = sScal.erasedMaskView();
    maskA.fill(0);
    maskB.fill(0);
    for (const idx of erased) {
      maskA[idx] = 1;
      maskB[idx] = 1;
      sSimd.shardView(idx).fill(0xaa);
      sScal.shardView(idx).fill(0x55);
    }
    sSimd.recover(CHEETAH_RECOVER_FLAGS.ALL);
    sScal.recover(CHEETAH_RECOVER_FLAGS.ALL);
    for (const idx of erased) {
      assertBytesEqual(sSimd.shardView(idx), orig[idx], `${cfg.label} SIMD128 recovered[${idx}]`);
      assertBytesEqual(sScal.shardView(idx), orig[idx], `${cfg.label} Scalar recovered[${idx}]`);
    }

    // 3. Incremental O(R*S) parity update (replacement + precomputed delta) vs full re-encode!
    const upd0Idx = 0;
    const upd1Idx = Math.min(cfg.K - 1, 3);
    if (upd1Idx > upd0Idx) {
      const new0 = new Uint8Array(cfg.S);
      const new1 = new Uint8Array(cfg.S);
      const delta1 = new Uint8Array(cfg.S);
      fillRandom(new0, rng);
      fillRandom(new1, rng);
      for (let b = 0; b < cfg.S; b++) delta1[b] = orig[upd1Idx][b] ^ new1[b];

      sSimd.updateParity([
        { originalIndex: upd0Idx, oldData: orig[upd0Idx], newData: new0 },
        { originalIndex: upd1Idx, oldData: null, newData: delta1 },
      ]);
      sSimd.shardView(upd0Idx).set(new0);
      sSimd.shardView(upd1Idx).set(new1);

      sScal.shardView(upd0Idx).set(new0);
      sScal.shardView(upd1Idx).set(new1);
      sScal.encode();

      assert.equal(sSimd.verify(), true, `${cfg.label}: verify after updateParity`);
      for (let r = 0; r < cfg.R; r++) {
        assertBytesEqual(
          sSimd.shardView(cfg.K + r),
          sScal.shardView(cfg.K + r),
          `${cfg.label} updateParity parity[${r}]`
        );
        orig[cfg.K + r] = sSimd.shardView(cfg.K + r).slice();
      }
      orig[upd0Idx] = new0;
      orig[upd1Idx] = new1;
    }

    // 4. Silent Bit-Rot Shard-EC locate + correct (2*e + s <= R)!
    if (cfg.R >= 4) {
      maskA.fill(0);
      maskB.fill(0);
      const erIdx = 1;
      const bad0 = Math.min(cfg.K - 1, 4);
      const bad1 = cfg.K + 1;
      // 1 known erasure + 1 unknown corrupted shard (2*1 + 1 = 3 <= R)
      maskA[erIdx] = 1;
      maskB[erIdx] = 1;
      sSimd.shardView(erIdx).fill(0);
      sScal.shardView(erIdx).fill(0);
      // Inject silent bit-rot into bad0!
      sSimd.shardView(bad0)[0] ^= 0x73;
      sSimd.shardView(bad0)[cfg.S >> 1] ^= 0xa9;
      sScal.shardView(bad0)[0] ^= 0x73;
      sScal.shardView(bad0)[cfg.S >> 1] ^= 0xa9;

      assert.equal(sSimd.verify(), false);
      const locA = sSimd.locate(true);
      const locB = sScal.locate(true);
      assert.equal(locA.ok, true);
      assert.equal(locB.ok, true);
      assert.deepEqual(locA.errorIndices, [bad0]);
      assert.deepEqual(locB.errorIndices, [bad0]);

      const corA = sSimd.correct(CHEETAH_CORRECT_FLAGS.ALL, true);
      const corB = sScal.correct(CHEETAH_CORRECT_FLAGS.ALL, true);
      assert.equal(corA.ok, true);
      assert.equal(corB.ok, true);
      assertBytesEqual(sSimd.shardView(erIdx), orig[erIdx], `${cfg.label} ShardEC erased`);
      assertBytesEqual(sSimd.shardView(bad0), orig[bad0], `${cfg.label} ShardEC healed`);
      assertBytesEqual(sScal.shardView(bad0), orig[bad0], `${cfg.label} Scalar ShardEC healed`);
      assert.equal(sSimd.verify(), true);

      // Collaborative IRS beyond R/2 (e = R - 1 multi-byte corrupted shards on 0 erasures when R == 4)!
      if (cfg.R === 4) {
        maskA.fill(0);
        const cIdxs = [0, 2, bad1]; // e = 3 > R/2 = 2!
        for (const ci of cIdxs) {
          const v = sSimd.shardView(ci);
          for (let b = 0; b < cfg.S; b += 7) v[b] ^= ((ci + 1) * 53 + b) & 0xff;
        }
        const irs = sSimd.correct(
          CHEETAH_CORRECT_FLAGS.ALL | CHEETAH_CORRECT_FLAGS.COLLABORATIVE_IRS,
          false
        );
        assert.equal(irs.ok, true, `${cfg.label} collaborative IRS e=3/R=4`);
        assert.deepEqual(irs.errorIndices, cIdxs.slice().sort((a, b) => a - b));
        for (const ci of cIdxs) {
          assertBytesEqual(sSimd.shardView(ci), orig[ci], `${cfg.label} IRS healed[${ci}]`);
        }
      }
    }
  } finally {
    sSimd.destroy();
    sScal.destroy();
  }
}

function benchEngine(mod, isa, cfg) {
  const rng = xorshift32(0x51515151);
  const s = mod.createStripe(cfg.K, cfg.R, cfg.S, {
    engine: cfg.engine,
    cpuIsa: isa,
  });
  const backup = new Array(cfg.R);
  try {
    for (let i = 0; i < cfg.K; i++) {
      fillRandom(s.shardView(i), rng);
    }
    s.encode();
    for (let e = 0; e < cfg.erased; e++) {
      backup[e] = s.shardView(e).slice();
    }

    const tEnc0 = performance.now();
    for (let r = 0; r < cfg.rounds; r++) {
      s.encode();
    }
    const tEnc1 = performance.now();

    const mask = s.erasedMaskView();
    mask.fill(0);
    for (let e = 0; e < cfg.erased; e++) mask[e] = 1;

    const tDec0 = performance.now();
    for (let r = 0; r < cfg.rounds; r++) {
      s.recover(CHEETAH_RECOVER_FLAGS.DATA_ONLY);
    }
    const tDec1 = performance.now();
    assertBytesEqual(s.shardView(0), backup[0], `${cfg.name} bench verify`);

    const dataBytes = cfg.rounds * cfg.K * cfg.S;
    const encMBps = dataBytes / (1024 * 1024) / ((tEnc1 - tEnc0) / 1000);
    const decMBps = dataBytes / (1024 * 1024) / ((tDec1 - tDec0) / 1000);
    return { encMBps, decMBps };
  } finally {
    s.destroy();
  }
}

async function main() {
  const wasmDir = resolveWasmDir();
  const simdPath = path.join(wasmDir, "cheetah_simd128.wasm");
  const scalarPath = path.join(wasmDir, "cheetah_scalar.wasm");
  const simdSize = fs.statSync(simdPath).size;
  const scalarSize = fs.statSync(scalarPath).size;

  const simdMod = await loadCheetahWasm(simdPath);
  const scalarMod = await loadCheetahWasm(scalarPath);

  assert.equal(WebAssembly.Module.imports(simdMod.module).length, 0);
  assert.equal(WebAssembly.Module.imports(scalarMod.module).length, 0);
  assert.equal(simdMod.detectedIsa(), CHEETAH_ISA.WASM_SIMD128);
  assert.equal(scalarMod.detectedIsa(), CHEETAH_ISA.SCALAR);
  assert.equal(simdMod.isaName(CHEETAH_ISA.WASM_SIMD128), "WASM_SIMD128");

  console.log(
    `[Cheetah WASM] Loaded 0-import reactors: cheetah_simd128.wasm (${simdSize} B, detected_isa=WASM_SIMD128) & cheetah_scalar.wasm (${scalarSize} B, detected_isa=SCALAR)`
  );

  const paritySuites = [
    { label: "DIRECT Cauchy 10+4 (S=4096, updateParity + ShardEC + IRS)", K: 10, R: 4, S: 4096, engine: CHEETAH_ENGINE.DIRECT, seed: 0x11 },
    { label: "GF256_LCH 64+16 (S=4096, pruned LCH-AFFT + updateParity + ShardEC)", K: 64, R: 16, S: 4096, engine: CHEETAH_ENGINE.GF256_LCH, seed: 0x22 },
    { label: "PHILCH16 256+32 (S=1024, Quadratic Tower LCH + FWHT + ShardEC)", K: 256, R: 32, S: 1024, engine: CHEETAH_ENGINE.PHILCH16, seed: 0x33 },
    { label: "PHILCH32 32+8 (S=1024, Double-Subfield GF(2^32) LCH + ShardEC)", K: 32, R: 8, S: 1024, engine: CHEETAH_ENGINE.PHILCH32, seed: 0x44 },
  ];
  for (const suite of paritySuites) {
    verifyEngineParity(simdMod, scalarMod, suite);
    console.log(`  [PASS] Bit-exact wire, recovery, updateParity & Shard-EC parity: ${suite.label}`);
  }

  const benches = [
    { name: "DIRECT 10+4 (S=32 KiB, 4 erasures)", K: 10, R: 4, S: 32768, erased: 4, engine: CHEETAH_ENGINE.DIRECT, rounds: 180 },
    { name: "GF256_LCH 64+16 (S=16 KiB, 16 erasures)", K: 64, R: 16, S: 16384, erased: 16, engine: CHEETAH_ENGINE.GF256_LCH, rounds: 32 },
    { name: "PHILCH16 256+32 (S=4 KiB, 32 erasures)", K: 256, R: 32, S: 4096, erased: 32, engine: CHEETAH_ENGINE.PHILCH16, rounds: 20 },
    { name: "PHILCH32 64+16 (S=8 KiB, 16 erasures)", K: 64, R: 16, S: 8192, erased: 16, engine: CHEETAH_ENGINE.PHILCH32, rounds: 24 },
  ];

  console.log("\n| Workload (Node V8) | Scalar Enc (MB/s) | SIMD128 Enc (MB/s) | Enc Speedup | Scalar Dec (MB/s) | SIMD128 Dec (MB/s) | Dec Speedup |");
  console.log("|---|---:|---:|---:|---:|---:|---:|");
  for (const b of benches) {
    benchEngine(scalarMod, CHEETAH_ISA.SCALAR, { ...b, rounds: 3 });
    benchEngine(simdMod, CHEETAH_ISA.WASM_SIMD128, { ...b, rounds: 3 });
    const sc = benchEngine(scalarMod, CHEETAH_ISA.SCALAR, b);
    const sm = benchEngine(simdMod, CHEETAH_ISA.WASM_SIMD128, b);
    console.log(
      `| ${b.name} | ${sc.encMBps.toFixed(1)} | ${sm.encMBps.toFixed(1)} | **${(sm.encMBps / sc.encMBps).toFixed(2)}x** | ${sc.decMBps.toFixed(1)} | ${sm.decMBps.toFixed(1)} | **${(sm.decMBps / sc.decMBps).toFixed(2)}x** |`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
