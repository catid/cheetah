// Live Node.js V8 Zero-Import ABI, Bit-Exact Parity & SIMD128 vs Scalar Benchmark Suite for Cheetah-RS.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import {
  CHEETAH_ALIGNMENT,
  CHEETAH_CORRECT_FLAGS,
  CHEETAH_ENGINE,
  CHEETAH_ISA,
  CHEETAH_RECOVER_FLAGS,
  CHEETAH_REPORT_TRUNCATED,
  CHEETAH_RESULT,
  CHEETAH_SCRUB_FLAGS,
  CHEETAH_SCRUB_MAX_BLOCK_BYTES,
  CHEETAH_SPIN_HOLD_OFF,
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


function runHostileWasmContractSuite(mod) {
  // 1. test_wasm_status_engine_isa_enum_parity
  for (const [k, v] of Object.entries(CHEETAH_RESULT)) {
    const s = mod.resultString(v);
    assert.ok(typeof s === "string" && s.length > 0 && !s.includes("UNKNOWN"), `resultString(${k}=${v}) -> ${s}`);
  }
  for (const [k, v] of Object.entries(CHEETAH_ENGINE)) {
    const s = mod.engineName(v);
    assert.ok(typeof s === "string" && s.length > 0 && !s.includes("UNKNOWN"), `engineName(${k}=${v}) -> ${s}`);
  }
  for (const [k, v] of Object.entries(CHEETAH_ISA)) {
    const s = mod.isaName(v);
    assert.ok(typeof s === "string" && s.length > 0 && !s.includes("UNKNOWN"), `isaName(${k}=${v}) -> ${s}`);
  }
  assert.equal(CHEETAH_ISA.WASM_SIMD128, 10);

  // 2. test_wasm_alloc_aligned_bounds (TA-C03: reject negative, float, NaN, >0x7FFFFF00, >=2^32 wrap)
  assert.equal(mod.allocAligned(0), 0);
  const p64 = mod.allocAligned(128);
  assert.ok(p64 > 0 && p64 % CHEETAH_ALIGNMENT === 0);
  mod.freeAligned(p64);
  mod.freeAligned(0);
  for (const badBytes of [-1, -64, 1.5, NaN, Infinity, 0x7fffff01, 0x100000000, 0x100010000]) {
    assert.throws(() => mod.allocAligned(badBytes), RangeError, `allocAligned(${badBytes}) must throw RangeError`);
  }
  for (const badPtr of [-1, 1.5, NaN, 0x100000000]) {
    assert.throws(() => mod.freeAligned(badPtr), RangeError, `freeAligned(${badPtr}) must throw RangeError`);
  }

  // 3. test_wasm_create_stripe_overflow_and_bounds (TA-C03: 65537 * 65536 >= 2^32 wraparound)
  assert.throws(() => mod.createStripe(65537, 0, 65536), RangeError);
  assert.throws(() => mod.createStripe(0, 4, 1024), RangeError);
  assert.throws(() => mod.createStripe(4, -1, 1024), RangeError);
  assert.throws(() => mod.createStripe(4, 2, 0), RangeError);
  assert.throws(() => mod.createStripe(4, 2, 0x40000000), RangeError);
  assert.throws(() => mod.createStripe(4, 2, 4294971392), RangeError); // 2^32 + 4096 must NEVER wrap to 4096
  assert.throws(() => mod.createStripe(100.7, 2, 1024), RangeError);
  assert.throws(() => mod.createStripe(4, 1.5, 1024), RangeError);
  assert.throws(() => mod.createStripe(4, 2, 1024.5), RangeError);
  for (const badMaxUpd of [0, -1, 1.5, NaN, "abc", null, Infinity]) {
    assert.throws(
      () => mod.createStripe(4, 2, 1024, { maxUpdates: badMaxUpd }),
      RangeError,
      `maxUpdates=${String(badMaxUpd)} must throw RangeError (never _metaPtr = 0)`
    );
  }

  // 4. test_wasm_update_parity_oversized_undersized_and_bad_index (TA-C03)
  const S = 256;
  const sess = mod.createStripe(4, 2, S, { engine: CHEETAH_ENGINE.DIRECT, maxUpdates: 2 });
  let paritySnap;
  try {
    const rng = xorshift32(0x12345678);
    for (let i = 0; i < 4; i++) fillRandom(sess.shardView(i), rng);
    sess.encode();
    paritySnap = [sess.shardView(4).slice(), sess.shardView(5).slice()];

    const validBuf = new Uint8Array(S).fill(0x3c);
    const shortBuf = new Uint8Array(S - 1).fill(0x11);
    const overShard = new Uint8Array(S + 1).fill(0x22);
    const overPitch = new Uint8Array(sess.shardPitch * 4).fill(0x77);

    // Oversized / undersized newData & oldData MUST throw RangeError and leave parities untouched!
    assert.throws(
      () => sess.updateParity([{ originalIndex: 0, oldData: null, newData: shortBuf }]),
      RangeError
    );
    assert.throws(
      () => sess.updateParity([{ originalIndex: 0, oldData: null, newData: overShard }]),
      RangeError
    );
    assert.throws(
      () => sess.updateParity([{ originalIndex: 0, oldData: null, newData: overPitch }]),
      RangeError
    );
    assert.throws(
      () => sess.updateParity([{ originalIndex: 0, oldData: shortBuf, newData: validBuf }]),
      RangeError
    );
    assert.throws(
      () => sess.updateParity([{ originalIndex: 0, oldData: overPitch, newData: validBuf }]),
      RangeError
    );
    // Out-of-range / 2^32-wrapping originalIndex MUST throw RangeError!
    for (const badIdx of [-1, 4, 99, 1.5, 0x100000000]) {
      assert.throws(
        () => sess.updateParity([{ originalIndex: badIdx, oldData: null, newData: validBuf }]),
        RangeError,
        `originalIndex=${badIdx} must throw RangeError`
      );
    }
    // Exceeding maxUpdates MUST throw RangeError!
    assert.throws(
      () =>
        sess.updateParity([
          { originalIndex: 0, oldData: null, newData: validBuf },
          { originalIndex: 1, oldData: null, newData: validBuf },
          { originalIndex: 2, oldData: null, newData: validBuf },
        ]),
      RangeError
    );
    // Non-Uint8Array buffers MUST throw TypeError!
    assert.throws(
      () => sess.updateParity([{ originalIndex: 0, oldData: null, newData: [1, 2, 3] }]),
      TypeError
    );
    // Verify parities remained 100% unmodified after all rejected calls!
    assertBytesEqual(sess.shardView(4), paritySnap[0], "hostile updateParity atomic parity[0]");
    assertBytesEqual(sess.shardView(5), paritySnap[1], "hostile updateParity atomic parity[1]");
    assert.equal(sess.verify(), true);

    // 5. test_wasm_locate_correct_failure_preserves_num_erasures (TA-C08: s = 3 > R = 2)
    const mask = sess.erasedMaskView();
    mask.fill(0);
    mask[0] = 1;
    mask[2] = 1;
    mask[5] = 1;
    const locFail = sess.locate(true);
    assert.equal(locFail.ok, false);
    assert.equal(locFail.status, CHEETAH_RESULT.NEED_MORE_DATA);
    assert.equal(locFail.numErasures, 3, "locate() must preserve native numErasures on s > R");
    const corFail = sess.correct(CHEETAH_CORRECT_FLAGS.ALL, true);
    assert.equal(corFail.ok, false);
    assert.equal(corFail.status, CHEETAH_RESULT.NEED_MORE_DATA);
    assert.equal(corFail.numErasures, 3, "correct() must preserve native numErasures on s > R");

    // Also verify UNCORRECTABLE preserves numErasures (s = 1, e = 1 -> 2*1 + 1 = 3 > R = 2)
    mask.fill(0);
    mask[1] = 1;
    sess.shardView(0)[0] ^= 0xff;
    const locUnc = sess.locate(true);
    assert.equal(locUnc.ok, false);
    assert.equal(locUnc.status, CHEETAH_RESULT.UNCORRECTABLE);
    assert.equal(locUnc.numErasures, 1, "locate() must preserve native numErasures on UNCORRECTABLE");

    // Invalid shardView indices (float, negative, >= N)
    for (const badShard of [-1, 6, 1.25, NaN]) {
      assert.throws(() => sess.shardView(badShard), RangeError);
    }
  } finally {
    sess.destroy();
  }

  // 6. test_wasm_post_destroy_rejects_all_methods_and_views (TA-C09: idempotent destroy + zero UAF)
  sess.destroy(); // Idempotent second destroy() MUST NOT throw or double-free!
  const dummy = new Uint8Array(S);
  assert.throws(() => sess.engine, /destroyed/);
  assert.throws(() => sess.isa, /destroyed/);
  assert.throws(() => sess.engineDetail, /destroyed/);
  assert.throws(() => sess.granularity, /destroyed/);
  assert.throws(() => sess.shardView(0), /destroyed/);
  assert.throws(() => sess.erasedMaskView(), /destroyed/);
  assert.throws(() => sess.encode(), /destroyed/);
  assert.throws(() => sess.recover(), /destroyed/);
  assert.throws(() => sess.verify(), /destroyed/);
  assert.throws(() => sess.locate(), /destroyed/);
  assert.throws(() => sess.correct(), /destroyed/);
  assert.throws(
    () => sess.updateParity([{ originalIndex: 0, oldData: null, newData: dummy }]),
    /destroyed/
  );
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

  for (const mod of [simdMod, scalarMod]) {
    const s = mod.createStripe(6, 3, 512);
    try {
      for (let i = 0; i < 6; i++) {
        const v = s.shardView(i);
        for (let b = 0; b < 512; b++) v[b] = (i * 41 + b * 17 + 9) & 0xff;
      }
      s.encode();
      const orig0 = new Uint8Array(s.shardView(0));
      const orig2 = new Uint8Array(s.shardView(2));
      const tags = s.witnessGenerate(0x123456789abcdef0n, 128);
      const origTags = new Uint8Array(tags);
      // Corrupt 2 data shards + 1 tag on block 1 (3 == R culprits, beyond floor(R/2) = 1!)
      s.shardView(0)[128 + 3] ^= 0x77;
      s.shardView(2)[128 + 99] ^= 0x33;
      tags[(7 * 4 + 1) * 16] ^= 0x01;
      const rep = s.scrubExtents(0x123456789abcdef0n, tags, 0, 128);
      assert.equal(rep.status, 0);
      assert.equal(rep.blocksTotal, 4);
      assert.equal(rep.blocksHealed, 1);
      assert.equal(rep.uncorrectableBlocks, 0);
      assert.equal(rep.tagsRegenerated, 1);
      assert.equal(rep.witnessMode, 1);
      assert.deepEqual(s.shardView(0), orig0);
      assert.deepEqual(s.shardView(2), orig2);
      assert.deepEqual(tags, origTags);
    } finally {
      s.destroy();
    }
  }
  console.log("  [PASS] WASM sub-block witnessGenerate & beyond-floor(R/2) scrubExtents (SIMD128 & Scalar)");

  for (const mod of [simdMod, scalarMod]) {
    assert.equal(CHEETAH_REPORT_TRUNCATED, 1);
    assert.equal(CHEETAH_SPIN_HOLD_OFF, 0xffffffff);
    assert.equal(CHEETAH_SCRUB_MAX_BLOCK_BYTES, 0x40000000);

    // Options threading/hint fields + numThreads getter + report maxLocations/flagsOut/truncated + PREVALIDATED + SCRUB_TAGLESS
    const s = mod.createStripe(6, 4, 512, {
      numThreads: 0,
      spinHoldUs: CHEETAH_SPIN_HOLD_OFF,
      hintShardBytes: 512,
      pool: 0,
    });
    try {
      assert.equal(s.numThreads, 1);
      const orig = [];
      for (let i = 0; i < 6; i++) {
        const v = s.shardView(i);
        for (let b = 0; b < 512; b++) v[b] = (i * 59 + b * 29 + 3) & 0xff;
      }
      s.encode();
      for (let i = 0; i < 10; i++) orig.push(new Uint8Array(s.shardView(i)));

      // 1. PREVALIDATED recover
      const em = s.erasedMaskView();
      em.fill(0);
      for (const idx of [0, 2, 5, 8]) {
        em[idx] = 1;
        s.shardView(idx).fill(0);
      }
      s.recover(CHEETAH_RECOVER_FLAGS.ALL | CHEETAH_RECOVER_FLAGS.PREVALIDATED);
      for (let i = 0; i < 10; i++) assert.deepEqual(s.shardView(i), orig[i]);

      // 2. locate & correct with maxLocations truncation + flagsOut + PREVALIDATED
      em.fill(0);
      s.shardView(1)[17] ^= 0xaa;
      s.shardView(4)[93] ^= 0x55; // 2 unknown errors (2*2 <= R=4)
      const loc0 = s.locate(false, 0);
      assert.equal(loc0.ok, true);
      assert.equal(loc0.numErrors, 2);
      assert.equal(loc0.maxLocations, 0);
      assert.equal(loc0.flagsOut, CHEETAH_REPORT_TRUNCATED);
      assert.equal(loc0.truncated, true);
      assert.deepEqual(loc0.errorIndices, []);

      const loc1 = s.locate(false, 1);
      assert.equal(loc1.ok, true);
      assert.equal(loc1.numErrors, 2);
      assert.equal(loc1.maxLocations, 1);
      assert.equal(loc1.flagsOut, CHEETAH_REPORT_TRUNCATED);
      assert.equal(loc1.truncated, true);
      assert.deepEqual(loc1.errorIndices, [1]);

      const cor1 = s.correct(
        CHEETAH_CORRECT_FLAGS.ALL | CHEETAH_CORRECT_FLAGS.PREVALIDATED,
        false,
        1
      );
      assert.equal(cor1.ok, true);
      assert.equal(cor1.numErrors, 2);
      assert.equal(cor1.maxLocations, 1);
      assert.equal(cor1.flagsOut, CHEETAH_REPORT_TRUNCATED);
      assert.equal(cor1.truncated, true);
      assert.deepEqual(cor1.errorIndices, [1]);
      for (let i = 0; i < 10; i++) assert.deepEqual(s.shardView(i), orig[i]);

      assert.throws(() => s.locate(false, -1), RangeError);
      assert.throws(() => s.locate(false, 11), RangeError);

      // 3. Tagless Mode B (SCRUB_TAGLESS, tagsInOut = null): |S| = 3 <= R - 1 = 3 verified promotion
      s.shardView(0)[0 * 128 + 5] ^= 0x11;
      s.shardView(3)[1 * 128 + 9] ^= 0x22;
      s.shardView(7)[2 * 128 + 13] ^= 0x33;
      // Block 3 has all 3 suspects {0, 3, 7} corrupted (> floor(4/2) = 2!)
      s.shardView(0)[3 * 128 + 1] ^= 0xa1;
      s.shardView(3)[3 * 128 + 2] ^= 0xa2;
      s.shardView(7)[3 * 128 + 3] ^= 0xa3;

      const repVerifyB = s.scrubExtents(0x7777n, null, CHEETAH_SCRUB_FLAGS.VERIFY_ONLY, 128);
      assert.equal(repVerifyB.status, 0);
      assert.equal(repVerifyB.witnessMode, 0);
      assert.equal(repVerifyB.blocksHealed, 4);
      assert.equal(repVerifyB.bytesRewritten, 0n);

      const repHealB = s.scrubExtents(0x7777n, null, CHEETAH_SCRUB_FLAGS.NONE, 128);
      assert.equal(repHealB.status, 0);
      assert.equal(repHealB.witnessMode, 0);
      assert.equal(repHealB.blocksHealed, 4);
      assert.equal(repHealB.uncorrectableBlocks, 0);
      assert.ok(repHealB.bytesRewritten > 0n);
      for (let i = 0; i < 10; i++) assert.deepEqual(s.shardView(i), orig[i]);

      // 4. Tagless Mode B boundary |S| == R = 4 requires ALLOW_UNVERIFIED_R_PROMOTION
      const s3 = mod.createStripe(6, 3, 512);
      try {
        const orig3 = [];
        for (let i = 0; i < 6; i++) s3.shardView(i).set(orig[i]);
        s3.encode();
        for (let i = 0; i < 9; i++) orig3.push(new Uint8Array(s3.shardView(i)));

        s3.shardView(0)[0 * 128 + 2] ^= 0x10;
        s3.shardView(2)[1 * 128 + 2] ^= 0x20;
        s3.shardView(4)[2 * 128 + 2] ^= 0x40;
        s3.shardView(0)[3 * 128 + 7] ^= 0x91;
        s3.shardView(2)[3 * 128 + 8] ^= 0x92;
        s3.shardView(4)[3 * 128 + 9] ^= 0x93;

        const repRefused = s3.scrubExtents(0x8888n, null, CHEETAH_SCRUB_FLAGS.NONE, 128);
        assert.equal(repRefused.status, CHEETAH_RESULT.UNCORRECTABLE);
        assert.equal(repRefused.blocksHealed, 3);
        assert.equal(repRefused.uncorrectableBlocks, 1);

        for (let i = 0; i < 9; i++) s3.shardView(i).set(orig3[i]);
        s3.shardView(0)[0 * 128 + 2] ^= 0x10;
        s3.shardView(2)[1 * 128 + 2] ^= 0x20;
        s3.shardView(4)[2 * 128 + 2] ^= 0x40;
        s3.shardView(0)[3 * 128 + 7] ^= 0x91;
        s3.shardView(2)[3 * 128 + 8] ^= 0x92;
        s3.shardView(4)[3 * 128 + 9] ^= 0x93;
        const repPromo = s3.scrubExtents(
          0x8888n,
          null,
          CHEETAH_SCRUB_FLAGS.ALLOW_UNVERIFIED_R_PROMOTION,
          128
        );
        assert.equal(repPromo.status, 0);
        assert.equal(repPromo.uncorrectableBlocks, 0);
        for (let i = 0; i < 9; i++) assert.deepEqual(s3.shardView(i), orig3[i]);
      } finally {
        s3.destroy();
      }
    } finally {
      s.destroy();
    }
    assert.throws(() => mod.createStripe(4, 2, 128, { numThreads: -1 }), RangeError);
    assert.throws(() => mod.createStripe(4, 2, 128, { spinHoldUs: -1 }), RangeError);
    assert.throws(() => mod.createStripe(4, 2, 128, { hintShardBytes: -1 }), RangeError);
  }
  console.log("  [PASS] WASM SCRUB_TAGLESS, PREVALIDATED, options threading/hint & ErrorReport truncation parity");

  runHostileWasmContractSuite(simdMod);
  runHostileWasmContractSuite(scalarMod);
  for (const mod of [simdMod, scalarMod]) {
    // R6 regressions: strict option/flag/stripeId/pow2 validation, partial-heal tag writeback & WASM-view detach/overlap!
    for (const badOpt of [
      { engine: NaN },
      { engine: 1.5 },
      { engine: -1 },
      { engine: 2 ** 32 },
      { cpuIsa: NaN },
      { ntPolicy: -1 },
    ]) {
      assert.throws(() => mod.createStripe(4, 2, 128, badOpt), RangeError);
    }
    const st = mod.createStripe(4, 2, 384);
    st.encode();
    for (const badFlags of [NaN, -1, 1.5, 2 ** 32]) {
      assert.throws(() => st.recover(badFlags), RangeError);
      assert.throws(() => st.correct(badFlags), RangeError);
      assert.throws(() => st.scrubScratchBytes(64, badFlags), RangeError);
      assert.throws(() => st.scrubExtents(1n, null, badFlags, 64), RangeError);
    }
    assert.throws(() => st.witnessGenerate(1n, 192), RangeError);
    assert.throws(() => st.witnessGenerate(-1n, 64), RangeError);
    assert.throws(() => st.witnessGenerate(1n << 64n, 64), RangeError);
    assert.throws(() => st.witnessGenerate(2 ** 53, 64), RangeError);
    st.destroy();

    const sp = mod.createStripe(4, 2, 128);
    for (let i = 0; i < 4; i++) {
      const v = sp.shardView(i);
      for (let b = 0; b < 128; b++) v[b] = (i * 41 + b * 17 + 3) & 0xff;
    }
    sp.encode();
    const goldTags = sp.witnessGenerate(0xfedcba9876543210n, 64);
    // Reject tagsInOut aliasing internal session shard memory
    assert.throws(() => sp.scrubExtents(0xfedcba9876543210n, mod.view(sp._shardsPtr, goldTags.byteLength), 0, 64), RangeError);
    const workTags = new Uint8Array(goldTags);
    sp.shardView(0)[0] ^= 0xff;
    sp.shardView(1)[0] ^= 0xff;
    sp.shardView(2)[0] ^= 0xff;
    sp.shardView(3)[64] ^= 0x5a;
    workTags[9 * 16] ^= 0xa5;
    const rep = sp.scrubExtents(0xfedcba9876543210n, workTags, 0, 64);
    assert.equal(rep.status, CHEETAH_RESULT.UNCORRECTABLE);
    assert.equal(rep.blocksHealed, 1);
    assert.equal(rep.tagsRegenerated, 1);
    assert.deepEqual(workTags.subarray(9 * 16, 10 * 16), goldTags.subarray(9 * 16, 10 * 16));
    sp.destroy();

    const sg = mod.createStripe(4, 2, 65536);
    for (let i = 0; i < 4; i++) sg.shardView(i).fill(i + 5);
    sg.encode();
    const tagsJs = sg.witnessGenerate(77n, 4096);
    const tPtr = mod.allocAligned(tagsJs.byteLength);
    const tView = mod.view(tPtr, tagsJs.byteLength);
    tView.set(tagsJs);
    sg.shardView(0)[0] ^= 0x22;
    tView[16] ^= 0x88;
    const repG = sg.scrubExtents(77n, tView, 0, 4096);
    assert.equal(repG.status, CHEETAH_RESULT.SUCCESS);
    assert.deepEqual(mod.view(tPtr, tagsJs.byteLength), tagsJs);
    mod.freeAligned(tPtr);
    sg.destroy();
  }
  console.log("  [PASS] Hostile WASM contract suite (allocAligned/createStripe overflow, updateParity OOB/short, s>R numErasures, post-destroy UAF, enum parity)");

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
