// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Freestanding zero-import, zero-copy ESM wrapper for Cheetah-RS WebAssembly (SIMD128 & Scalar).
// Supports all 4 MDS Reed-Solomon engines (DIRECT, GF256_LCH, PHILCH16, PHILCH32), O(R*S)
// incremental parity updates, and Shard-EC silent bit-rot error location & correction.

export const CHEETAH_RESULT = Object.freeze({
  SUCCESS: 0,
  NEED_MORE_DATA: -1,
  INVALID_ARGUMENT: -2,
  INVALID_COUNTS: -3,
  INVALID_SIZE: -4,
  BAD_ALIGNMENT: -5,
  WORKSPACE_TOO_SMALL: -6,
  UNSUPPORTED: -7,
  PLATFORM_UNSUPPORTED: -8,
  OUT_OF_MEMORY: -9,
  INTERNAL_ERROR: -10,
  UNCORRECTABLE: -11,
});

/**
 * Wire-format Reed-Solomon engine selector (`CheetahEngine`).
 * Warning: explicit engines (`DIRECT`, `GF256_LCH`, `PHILCH16`, `PHILCH32`) use distinct generator
 * matrices for `R >= 3` (and `R == 2, K >= 2`) and are not wire-interchangeable; cooperating
 * encoders and decoders must resolve to the same engine and exact `shardBytes`.
 */
export const CHEETAH_ENGINE = Object.freeze({
  AUTO: 0,
  DIRECT: 1,
  GF256_LCH: 2,
  PHILCH16: 3,
  PHILCH32: 4,
});

export const CHEETAH_ISA = Object.freeze({
  AUTO: 0,
  SCALAR: 1,
  SSSE3: 2,
  AVX2: 3,
  AVX2_GFNI: 4,
  NEON: 5,
  AVX512_GFNI: 6,
  AVX512: 7,
  NEON_SHA3: 8,
  SVE2: 9,
  WASM_SIMD128: 10,
});

export const CHEETAH_NT = Object.freeze({
  AUTO: 0,
  OFF: 1,
  ALWAYS: 2,
});

export const CHEETAH_OP = Object.freeze({
  ENCODE: 1 << 0,
  RECOVER: 1 << 1,
  VERIFY: 1 << 2,
  LOCATE: 1 << 3,
  CORRECT: 1 << 4,
  UPDATE: 1 << 5,
  ALL: 0x3f,
});

export const CHEETAH_RECOVER_FLAGS = Object.freeze({
  DATA_ONLY: 0,
  ALL: 1,
  PREVALIDATED: 1 << 7,
});

export const CHEETAH_CORRECT_FLAGS = Object.freeze({
  DATA_ONLY: 0,
  ALL: 1,
  COLLABORATIVE_IRS: 4,
  PREVALIDATED: 1 << 7,
});

export const CHEETAH_SCRUB_FLAGS = Object.freeze({
  NONE: 0,
  VERIFY_ONLY: 1 << 0,
  DATA_ONLY: 1 << 1,
  ALLOW_UNVERIFIED_R_PROMOTION: 1 << 2,
});

export const CHEETAH_REPORT_TRUNCATED = 1;
export const CHEETAH_SPIN_HOLD_OFF = 0xffffffff;

export const CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES = 4096;
export const CHEETAH_SCRUB_MIN_BLOCK_BYTES = 64;
export const CHEETAH_SCRUB_MAX_BLOCK_BYTES = 0x40000000;

export const CHEETAH_ALIGNMENT = 64;
const MAX_WASM_ALLOC_BYTES = 0x7fffff00;
const MAX_WASM_SHARD_BYTES = 0x3fffffff;
const MAX_SHARDS = 0x01000000;

const TEXT_DEC = new TextDecoder("utf-8");

function readCString(u8, ptr) {
  if (!ptr) return "";
  let end = ptr;
  while (u8[end] !== 0) end++;
  return TEXT_DEC.decode(u8.subarray(ptr, end));
}

function alignUp64Safe(n) {
  const rem = n % 64;
  return rem === 0 ? n : n + (64 - rem);
}

function validateUint32Arg(val, name) {
  if (!Number.isSafeInteger(val) || val < 0 || val > 0xffffffff) {
    throw new RangeError(`${name} (${val}) must be an integer in [0, 0xffffffff]`);
  }
  return val >>> 0;
}

function validateUint64StripeId(stripeId) {
  if (typeof stripeId === "bigint") {
    if (stripeId < 0n || stripeId > 0xffffffffffffffffn) {
      throw new RangeError(
        `stripeId (${stripeId}) must be an unsigned 64-bit integer in [0, 2^64 - 1]`
      );
    }
    return stripeId;
  }
  if (typeof stripeId === "number") {
    if (!Number.isSafeInteger(stripeId) || stripeId < 0) {
      throw new RangeError(
        `stripeId (${stripeId}) must be a safe non-negative integer (use BigInt for >= 2^53)`
      );
    }
    return BigInt(stripeId);
  }
  throw new TypeError(`stripeId must be a bigint or safe non-negative number`);
}

export class CheetahWasmModule {
  constructor(instance, module) {
    this.instance = instance;
    this.module = module;
    this.exports = instance.exports;
    if (typeof this.exports._initialize === "function") {
      this.exports._initialize();
    }
    this._buf = null;
    this._u8 = null;
    this._dv = null;
    this._refreshViews();
  }

  _refreshViews() {
    const buf = this.exports.memory.buffer;
    if (buf !== this._buf) {
      this._buf = buf;
      this._u8 = new Uint8Array(buf);
      this._dv = new DataView(buf);
    }
  }

  get memoryBuffer() {
    this._refreshViews();
    return this._buf;
  }

  get heapU8() {
    this._refreshViews();
    return this._u8;
  }

  get dataView() {
    this._refreshViews();
    return this._dv;
  }

  view(ptr, len) {
    if (!Number.isSafeInteger(ptr) || ptr < 0 || !Number.isSafeInteger(len) || len < 0) {
      throw new RangeError(`view(${ptr}, ${len}): invalid bounds`);
    }
    this._refreshViews();
    if (ptr + len > this._u8.byteLength) {
      throw new RangeError(`view(${ptr}, ${len}) exceeds WASM memory (${this._u8.byteLength} B)`);
    }
    return this._u8.subarray(ptr, ptr + len);
  }

  allocAligned(bytes) {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > MAX_WASM_ALLOC_BYTES) {
      throw new RangeError(
        `allocAligned(${bytes}): bytes must be a safe integer in [0, 0x7fffff00]`
      );
    }
    if (bytes === 0) return 0;
    const ptr = this.exports.cheetah_alloc_aligned(bytes) >>> 0;
    if (ptr === 0) {
      throw new Error(`cheetah_alloc_aligned(${bytes}) failed`);
    }
    return ptr;
  }

  freeAligned(ptr) {
    if (ptr === 0 || ptr === null || ptr === undefined) return;
    if (!Number.isSafeInteger(ptr) || ptr < 0 || ptr > 0xffffffff) {
      throw new RangeError(`freeAligned(${ptr}): invalid pointer`);
    }
    this.exports.cheetah_free_aligned(ptr >>> 0);
  }

  detectedIsa() {
    return this.exports.cheetah_detected_isa() >>> 0;
  }

  resultString(rc) {
    return readCString(this.heapU8, this.exports.cheetah_result_string(rc | 0) >>> 0);
  }

  engineName(engine) {
    return readCString(this.heapU8, this.exports.cheetah_engine_name(engine >>> 0) >>> 0);
  }

  isaName(isa) {
    return readCString(this.heapU8, this.exports.cheetah_isa_name(isa >>> 0) >>> 0);
  }

  createStripe(originalCount, recoveryCount, shardBytes, options = {}) {
    return new CheetahStripeSession(this, originalCount, recoveryCount, shardBytes, options);
  }
}

export async function loadCheetahWasm(source) {
  let bytes;
  if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
    bytes = source;
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    bytes = await source.arrayBuffer();
  } else if (typeof source === "string" || source instanceof URL) {
    if (typeof process !== "undefined" && process.versions?.node) {
      const { readFile } = await import("node:fs/promises");
      bytes = await readFile(source);
    } else {
      const resp = await fetch(source);
      if (!resp.ok) throw new Error(`Failed to fetch ${source}: ${resp.status}`);
      bytes = await resp.arrayBuffer();
    }
  } else {
    throw new TypeError("loadCheetahWasm expected path, URL, Response, ArrayBuffer, or Uint8Array");
  }
  const mod = await WebAssembly.compile(bytes);
  const inst = await WebAssembly.instantiate(mod, {});
  return new CheetahWasmModule(inst, mod);
}

/**
 * Reusable zero-copy, zero-hot-allocation stripe session holding a CheetahPlan,
 * 64-byte-aligned workspace, and N = K + R 64-byte-aligned shard buffers in WASM memory.
 */
export class CheetahStripeSession {
  constructor(wasm, K, R, shardBytes, options = {}) {
    if (!(wasm instanceof CheetahWasmModule)) {
      throw new TypeError("CheetahStripeSession expected a CheetahWasmModule instance");
    }
    if (!Number.isSafeInteger(K) || K <= 0 || K > MAX_SHARDS) {
      throw new RangeError(`originalCount (${K}) must be an integer in [1, ${MAX_SHARDS}]`);
    }
    if (!Number.isSafeInteger(R) || R < 0 || K + R > MAX_SHARDS) {
      throw new RangeError(
        `recoveryCount (${R}) must be an integer >= 0 with K + R <= ${MAX_SHARDS}`
      );
    }
    if (!Number.isSafeInteger(shardBytes) || shardBytes <= 0 || shardBytes > MAX_WASM_SHARD_BYTES) {
      throw new RangeError(
        `shardBytes (${shardBytes}) must be an integer in [1, 0x3fffffff]`
      );
    }
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (options.engine !== undefined) {
      validateUint32Arg(options.engine, "options.engine");
    }
    if (options.cpuIsa !== undefined) {
      validateUint32Arg(options.cpuIsa, "options.cpuIsa");
    }
    if (options.ntPolicy !== undefined) {
      validateUint32Arg(options.ntPolicy, "options.ntPolicy");
    }
    if (
      options.maxUpdates !== undefined &&
      (!Number.isSafeInteger(options.maxUpdates) || options.maxUpdates < 1)
    ) {
      throw new RangeError(`options.maxUpdates (${options.maxUpdates}) must be a positive integer`);
    }
    if (
      options.numThreads !== undefined &&
      (!Number.isSafeInteger(options.numThreads) ||
        options.numThreads < 0 ||
        options.numThreads > 0xffffffff)
    ) {
      throw new RangeError(`options.numThreads (${options.numThreads}) must be a uint32 >= 0`);
    }
    if (
      options.spinHoldUs !== undefined &&
      (!Number.isSafeInteger(options.spinHoldUs) ||
        options.spinHoldUs < 0 ||
        options.spinHoldUs > 0xffffffff)
    ) {
      throw new RangeError(`options.spinHoldUs (${options.spinHoldUs}) must be a uint32 >= 0`);
    }
    if (
      options.hintShardBytes !== undefined &&
      (!Number.isSafeInteger(options.hintShardBytes) ||
        options.hintShardBytes < 0 ||
        options.hintShardBytes > MAX_WASM_SHARD_BYTES)
    ) {
      throw new RangeError(
        `options.hintShardBytes (${options.hintShardBytes}) must be an integer in [0, 0x3fffffff]`
      );
    }
    if (
      options.pool !== undefined &&
      options.pool !== null &&
      (!Number.isSafeInteger(options.pool) || options.pool < 0 || options.pool > 0xffffffff)
    ) {
      throw new RangeError(`options.pool (${options.pool}) must be a 32-bit WASM pointer or 0`);
    }

    this.wasm = wasm;
    this.K = K;
    this.R = R;
    this.N = K + R;
    this.shardBytes = shardBytes;
    this.shardPitch = Math.max(64, alignUp64Safe(shardBytes));
    this.maxUpdates = Math.min(this.K, options.maxUpdates ?? Math.min(this.K, 16));
    this.workspaceBytes = 0;

    this._metaPtr = 0;
    this._planPtr = 0;
    this._wsPtr = 0;
    this._shardsPtr = 0;
    this._updBufPtr = 0;
    this._validPtr = 0;
    this._reportPtr = 0;
    this._errIdxPtr = 0;
    this._origPtrsPtr = 0;
    this._recPtrsPtr = 0;
    this._allPtrsPtr = 0;
    this._updArrPtr = 0;
    this._erasedPtr = 0;
    this._scrubReportPtr = 0;
    this._scrubWsPtr = 0;
    this._scrubWsBytes = 0;
    this._tagsPtr = 0;
    this._tagsCapBytes = 0;
    this._metaBytes = 0;
    this._totalShardsBytes = this.N * this.shardPitch;
    this._totalUpdBytes = this.maxUpdates * 2 * this.shardPitch;

    const totalShardsBytes = this._totalShardsBytes;
    const totalUpdBytes = this._totalUpdBytes;
    if (
      !Number.isSafeInteger(totalShardsBytes) ||
      totalShardsBytes > MAX_WASM_ALLOC_BYTES ||
      !Number.isSafeInteger(totalUpdBytes) ||
      totalUpdBytes > MAX_WASM_ALLOC_BYTES
    ) {
      throw new RangeError(
        `Stripe buffer footprint (${totalShardsBytes} B) exceeds 32-bit WASM allocation limit`
      );
    }

    // Meta scratch block (64B aligned):
    //   [0..28)    CheetahOptions
    //   [32..36)   CheetahPlan* out_plan
    //   [36..40)   size_t out_scratch
    //   [40..44)   uint8_t out_valid + pad
    //   [44..64)   CheetahErrorReport (20 B)
    //   [64..64 + 4*N)     uint32_t error_indices[N]
    //   [.. + 4*K)         const void* orig_ptrs[K]
    //   [.. + 4*R)         void* rec_ptrs[R]
    //   [.. + 4*N)         void* all_ptrs[N]
    //   [.. + 12*U)        CheetahParityUpdate[maxUpdates]
    //   [.. + N)           uint8_t erased[N]
    const errIdxOff = 64;
    const origPtrsOff = errIdxOff + this.N * 4;
    const recPtrsOff = origPtrsOff + this.K * 4;
    const allPtrsOff = recPtrsOff + Math.max(1, this.R) * 4;
    const updArrOff = allPtrsOff + this.N * 4;
    const erasedOff = updArrOff + this.maxUpdates * 12;
    const scrubRepOff = (erasedOff + this.N + 7) & ~7;
    const metaBytes = alignUp64Safe(scrubRepOff + 64);
    this._metaBytes = metaBytes;

    try {
      this._metaPtr = wasm.allocAligned(metaBytes);
      const dv = wasm.dataView;
      const u8 = wasm.heapU8;
      u8.fill(0, this._metaPtr, this._metaPtr + metaBytes);

      dv.setUint32(this._metaPtr + 0, options.engine ?? CHEETAH_ENGINE.AUTO, true);
      dv.setUint32(this._metaPtr + 4, options.cpuIsa ?? CHEETAH_ISA.AUTO, true);
      dv.setUint32(this._metaPtr + 8, (options.numThreads ?? 1) >>> 0, true);
      dv.setUint32(this._metaPtr + 12, (options.spinHoldUs ?? 0) >>> 0, true);
      dv.setUint32(this._metaPtr + 16, options.ntPolicy ?? CHEETAH_NT.AUTO, true);
      dv.setUint32(this._metaPtr + 20, (options.hintShardBytes ?? this.shardBytes) >>> 0, true);
      dv.setUint32(this._metaPtr + 24, (options.pool ?? 0) >>> 0, true);

      const rc =
        wasm.exports.cheetah_plan_create(this.K, this.R, this._metaPtr, this._metaPtr + 32) | 0;
      if (rc !== CHEETAH_RESULT.SUCCESS) {
        throw new Error(`cheetah_plan_create failed: ${wasm.resultString(rc)} (${rc})`);
      }
      this._planPtr = wasm.dataView.getUint32(this._metaPtr + 32, true);

      if ((wasm.exports.cheetah_plan_original_count(this._planPtr) >>> 0) !== this.K ||
          (wasm.exports.cheetah_plan_recovery_count(this._planPtr) >>> 0) !== this.R) {
        throw new Error("Cheetah plan geometry mismatch");
      }
      const opMask =
        this.R > 0
          ? CHEETAH_OP.ALL
          : CHEETAH_OP.ENCODE | CHEETAH_OP.RECOVER;
      const scRc =
        wasm.exports.cheetah_plan_scratch_bytes(
          this._planPtr,
          this.shardBytes,
          opMask,
          this.maxUpdates,
          this._metaPtr + 36
        ) | 0;
      if (scRc !== CHEETAH_RESULT.SUCCESS) {
        throw new Error(`cheetah_plan_scratch_bytes failed: ${wasm.resultString(scRc)} (${scRc})`);
      }
      this.workspaceBytes = wasm.dataView.getUint32(this._metaPtr + 36, true);
      if (this.workspaceBytes > 0) {
        this._wsPtr = wasm.allocAligned(this.workspaceBytes);
      }

      this._shardsPtr = wasm.allocAligned(totalShardsBytes);
      this._updBufPtr = wasm.allocAligned(totalUpdBytes);

      this._validPtr = this._metaPtr + 40;
      this._reportPtr = this._metaPtr + 44;
      this._errIdxPtr = this._metaPtr + errIdxOff;
      this._origPtrsPtr = this._metaPtr + origPtrsOff;
      this._recPtrsPtr = this._metaPtr + recPtrsOff;
      this._allPtrsPtr = this._metaPtr + allPtrsOff;
      this._updArrPtr = this._metaPtr + updArrOff;
      this._erasedPtr = this._metaPtr + erasedOff;
      this._scrubReportPtr = this._metaPtr + scrubRepOff;

      // Populate stationary pointer arrays once (zero hot-path pointer marshaling!)
      const dv2 = wasm.dataView;
      for (let i = 0; i < this.K; i++) {
        const p = this._shardsPtr + i * this.shardPitch;
        dv2.setUint32(this._origPtrsPtr + i * 4, p, true);
        dv2.setUint32(this._allPtrsPtr + i * 4, p, true);
      }
      for (let r = 0; r < this.R; r++) {
        const p = this._shardsPtr + (this.K + r) * this.shardPitch;
        dv2.setUint32(this._recPtrsPtr + r * 4, p, true);
        dv2.setUint32(this._allPtrsPtr + (this.K + r) * 4, p, true);
      }
    } catch (e) {
      this.destroy();
      throw e;
    }
  }

  _assertAlive() {
    if (!this._planPtr) {
      throw new Error("CheetahStripeSession has already been destroyed");
    }
  }

  _overlapsRange(aLo, aLen, bLo, bLen) {
    return aLen > 0 && bLen > 0 && bLo !== 0 && aLo < bLo + bLen && bLo < aLo + aLen;
  }

  _overlapsSessionInternal(off, len) {
    return (
      this._overlapsRange(off, len, this._metaPtr, this._metaBytes) ||
      this._overlapsRange(off, len, this._wsPtr, this.workspaceBytes) ||
      this._overlapsRange(off, len, this._shardsPtr, this._totalShardsBytes) ||
      this._overlapsRange(off, len, this._updBufPtr, this._totalUpdBytes) ||
      this._overlapsRange(off, len, this._scrubWsPtr, this._scrubWsBytes) ||
      this._overlapsRange(off, len, this._tagsPtr, this._tagsCapBytes)
    );
  }

  get engine() {
    this._assertAlive();
    return this.wasm.exports.cheetah_plan_engine(this._planPtr) >>> 0;
  }

  get isa() {
    this._assertAlive();
    return this.wasm.exports.cheetah_plan_isa(this._planPtr) >>> 0;
  }

  get engineDetail() {
    this._assertAlive();
    return readCString(
      this.wasm.heapU8,
      this.wasm.exports.cheetah_plan_engine_detail(this._planPtr) >>> 0
    );
  }

  get numThreads() {
    this._assertAlive();
    return this.wasm.exports.cheetah_plan_num_threads(this._planPtr) >>> 0;
  }

  get granularity() {
    this._assertAlive();
    return this.wasm.exports.cheetah_plan_granularity(this._planPtr) >>> 0;
  }

  /** Direct zero-copy `Uint8Array` view of shard `idx` (`0..K-1` data, `K..K+R-1` parity). */
  shardView(idx) {
    this._assertAlive();
    if (!Number.isInteger(idx) || idx < 0 || idx >= this.N) {
      throw new RangeError(`shard index ${idx} out of [0, ${this.N})`);
    }
    return this.wasm.view(this._shardsPtr + idx * this.shardPitch, this.shardBytes);
  }

  /** Direct zero-copy `Uint8Array` view of the N-byte erasure mask (`0` = present, `1` = erased). */
  erasedMaskView() {
    this._assertAlive();
    return this.wasm.view(this._erasedPtr, this.N);
  }

  encode() {
    this._assertAlive();
    const rc =
      this.wasm.exports.cheetah_plan_encode(
        this._planPtr,
        this.shardBytes,
        this._origPtrsPtr,
        this.R > 0 ? this._recPtrsPtr : 0,
        this._wsPtr,
        this.workspaceBytes
      ) | 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      throw new Error(`cheetah_plan_encode failed: ${this.wasm.resultString(rc)} (${rc})`);
    }
  }

  recover(flags = CHEETAH_RECOVER_FLAGS.ALL) {
    this._assertAlive();
    const uFlags = validateUint32Arg(flags, "flags");
    const rc =
      this.wasm.exports.cheetah_plan_recover(
        this._planPtr,
        this.shardBytes,
        this._allPtrsPtr,
        this._erasedPtr,
        uFlags,
        this._wsPtr,
        this.workspaceBytes
      ) | 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      throw new Error(`cheetah_plan_recover failed: ${this.wasm.resultString(rc)} (${rc})`);
    }
  }

  verify() {
    this._assertAlive();
    const rc =
      this.wasm.exports.cheetah_plan_verify(
        this._planPtr,
        this.shardBytes,
        this._origPtrsPtr,
        this._recPtrsPtr,
        this._validPtr,
        this._wsPtr,
        this.workspaceBytes
      ) | 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      throw new Error(`cheetah_plan_verify failed: ${this.wasm.resultString(rc)} (${rc})`);
    }
    return this.wasm.heapU8[this._validPtr] === 1;
  }

  _validateMaxLocations(maxLocations) {
    if (!Number.isSafeInteger(maxLocations) || maxLocations < 0 || maxLocations > this.N) {
      throw new RangeError(
        `maxLocations (${maxLocations}) must be an integer in [0, ${this.N}]`
      );
    }
    return maxLocations >>> 0;
  }

  locate(hasErasures = true, maxLocations = this.N) {
    this._assertAlive();
    const maxLoc = this._validateMaxLocations(maxLocations);
    const dv = this.wasm.dataView;
    dv.setUint32(this._reportPtr + 0, maxLoc > 0 ? this._errIdxPtr : 0, true);
    dv.setUint32(this._reportPtr + 4, maxLoc, true);
    dv.setUint32(this._reportPtr + 8, 0, true);
    dv.setUint32(this._reportPtr + 12, 0, true);
    dv.setUint32(this._reportPtr + 16, 0, true);
    const rc =
      this.wasm.exports.cheetah_plan_locate(
        this._planPtr,
        this.shardBytes,
        this._allPtrsPtr,
        hasErasures ? this._erasedPtr : 0,
        this._reportPtr,
        this._wsPtr,
        this.workspaceBytes
      ) | 0;
    const dv2 = this.wasm.dataView;
    const numErasures =
      rc !== CHEETAH_RESULT.INVALID_ARGUMENT
        ? dv2.getUint32(this._reportPtr + 12, true) >>> 0
        : 0;
    const flagsOut =
      rc !== CHEETAH_RESULT.INVALID_ARGUMENT
        ? dv2.getUint32(this._reportPtr + 16, true) >>> 0
        : 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      return {
        ok: false,
        status: rc,
        numErrors: 0,
        numErasures,
        maxLocations: maxLoc,
        flagsOut,
        truncated: (flagsOut & CHEETAH_REPORT_TRUNCATED) !== 0,
        errorIndices: [],
      };
    }
    const numErrors = dv2.getUint32(this._reportPtr + 8, true) >>> 0;
    const count = Math.min(numErrors, maxLoc);
    const errorIndices = [];
    for (let i = 0; i < count; i++) {
      errorIndices.push(dv2.getUint32(this._errIdxPtr + i * 4, true) >>> 0);
    }
    return {
      ok: true,
      status: rc,
      numErrors,
      numErasures,
      maxLocations: maxLoc,
      flagsOut,
      truncated: (flagsOut & CHEETAH_REPORT_TRUNCATED) !== 0,
      errorIndices,
    };
  }

  correct(flags = CHEETAH_CORRECT_FLAGS.ALL, hasErasures = true, maxLocations = this.N) {
    this._assertAlive();
    const uFlags = validateUint32Arg(flags, "flags");
    const maxLoc = this._validateMaxLocations(maxLocations);
    const dv = this.wasm.dataView;
    dv.setUint32(this._reportPtr + 0, maxLoc > 0 ? this._errIdxPtr : 0, true);
    dv.setUint32(this._reportPtr + 4, maxLoc, true);
    dv.setUint32(this._reportPtr + 8, 0, true);
    dv.setUint32(this._reportPtr + 12, 0, true);
    dv.setUint32(this._reportPtr + 16, 0, true);
    const rc =
      this.wasm.exports.cheetah_plan_correct(
        this._planPtr,
        this.shardBytes,
        this._allPtrsPtr,
        hasErasures ? this._erasedPtr : 0,
        uFlags,
        this._reportPtr,
        this._wsPtr,
        this.workspaceBytes
      ) | 0;
    const dv2 = this.wasm.dataView;
    const numErasures =
      rc !== CHEETAH_RESULT.INVALID_ARGUMENT
        ? dv2.getUint32(this._reportPtr + 12, true) >>> 0
        : 0;
    const flagsOut =
      rc !== CHEETAH_RESULT.INVALID_ARGUMENT
        ? dv2.getUint32(this._reportPtr + 16, true) >>> 0
        : 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      return {
        ok: false,
        status: rc,
        numErrors: 0,
        numErasures,
        maxLocations: maxLoc,
        flagsOut,
        truncated: (flagsOut & CHEETAH_REPORT_TRUNCATED) !== 0,
        errorIndices: [],
      };
    }
    const numErrors = dv2.getUint32(this._reportPtr + 8, true) >>> 0;
    const count = Math.min(numErrors, maxLoc);
    const errorIndices = [];
    for (let i = 0; i < count; i++) {
      errorIndices.push(dv2.getUint32(this._errIdxPtr + i * 4, true) >>> 0);
    }
    return {
      ok: true,
      status: rc,
      numErrors,
      numErasures,
      maxLocations: maxLoc,
      flagsOut,
      truncated: (flagsOut & CHEETAH_REPORT_TRUNCATED) !== 0,
      errorIndices,
    };
  }

  updateParity(updates) {
    this._assertAlive();
    if (!Array.isArray(updates)) {
      throw new TypeError("updates must be an Array of CheetahParityUpdateInput");
    }
    if (updates.length > this.maxUpdates) {
      throw new RangeError(`updates.length (${updates.length}) > maxUpdates (${this.maxUpdates})`);
    }
    // Pre-validate every entry before mutating WASM staging memory (transactional contract).
    for (let i = 0; i < updates.length; i++) {
      const u = updates[i];
      if (u === null || typeof u !== "object") {
        throw new TypeError(`updates[${i}] must be an object`);
      }
      if (
        !Number.isInteger(u.originalIndex) ||
        u.originalIndex < 0 ||
        u.originalIndex >= this.K
      ) {
        throw new RangeError(
          `updates[${i}].originalIndex (${u.originalIndex}) out of [0, ${this.K})`
        );
      }
      if (u.oldData !== undefined && u.oldData !== null) {
        if (!(u.oldData instanceof Uint8Array)) {
          throw new TypeError(`updates[${i}].oldData must be a Uint8Array, null, or undefined`);
        }
        if (u.oldData.byteLength !== this.shardBytes) {
          throw new RangeError(
            `updates[${i}].oldData.byteLength (${u.oldData.byteLength}) !== shardBytes (${this.shardBytes})`
          );
        }
        if (
          u.oldData.buffer === this.wasm.memoryBuffer &&
          this._overlapsRange(u.oldData.byteOffset, this.shardBytes, this._updBufPtr, this._totalUpdBytes)
        ) {
          throw new RangeError(`updates[${i}].oldData overlaps internal update staging buffer`);
        }
      }
      if (!(u.newData instanceof Uint8Array)) {
        throw new TypeError(`updates[${i}].newData must be a Uint8Array`);
      }
      if (u.newData.byteLength !== this.shardBytes) {
        throw new RangeError(
          `updates[${i}].newData.byteLength (${u.newData.byteLength}) !== shardBytes (${this.shardBytes})`
        );
      }
      if (
        u.newData.buffer === this.wasm.memoryBuffer &&
        this._overlapsRange(u.newData.byteOffset, this.shardBytes, this._updBufPtr, this._totalUpdBytes)
      ) {
        throw new RangeError(`updates[${i}].newData overlaps internal update staging buffer`);
      }
    }

    const u8 = this.wasm.heapU8;
    const dv = this.wasm.dataView;
    for (let i = 0; i < updates.length; i++) {
      const u = updates[i];
      const oldSlot = this._updBufPtr + (2 * i + 0) * this.shardPitch;
      const newSlot = this._updBufPtr + (2 * i + 1) * this.shardPitch;
      let oldPtr = 0;
      if (u.oldData !== undefined && u.oldData !== null) {
        u8.set(u.oldData, oldSlot);
        oldPtr = oldSlot;
      }
      u8.set(u.newData, newSlot);
      dv.setUint32(this._updArrPtr + i * 12 + 0, oldPtr, true);
      dv.setUint32(this._updArrPtr + i * 12 + 4, newSlot, true);
      dv.setUint32(this._updArrPtr + i * 12 + 8, u.originalIndex, true);
    }
    const rc =
      this.wasm.exports.cheetah_plan_update_parity(
        this._planPtr,
        this.shardBytes,
        this._updArrPtr,
        updates.length,
        this._recPtrsPtr,
        this._wsPtr,
        this.workspaceBytes
      ) | 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      throw new Error(`cheetah_plan_update_parity failed: ${this.wasm.resultString(rc)} (${rc})`);
    }
  }

  _validateScrubBlockBytes(blockBytes) {
    if (!Number.isSafeInteger(blockBytes) || blockBytes < 0) {
      throw new RangeError(`blockBytes (${blockBytes}) must be 0 or >= 64`);
    }
    const effBlk = blockBytes === 0 ? CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES : blockBytes;
    const gran = this.granularity;
    if (
      effBlk < CHEETAH_SCRUB_MIN_BLOCK_BYTES ||
      effBlk > CHEETAH_SCRUB_MAX_BLOCK_BYTES ||
      effBlk > MAX_WASM_SHARD_BYTES ||
      (effBlk & (effBlk - 1)) !== 0 ||
      (gran > 1 && effBlk % gran !== 0) ||
      this.shardBytes % effBlk !== 0
    ) {
      throw new RangeError(
        `blockBytes (${effBlk}) must be a power of two >= 64 dividing shardBytes (${this.shardBytes})`
      );
    }
    return effBlk;
  }

  _ensureTagsBuf(needBytes) {
    if (needBytes > this._tagsCapBytes) {
      const ptr = this.wasm.allocAligned(needBytes);
      this.wasm.freeAligned(this._tagsPtr);
      this._tagsPtr = ptr;
      this._tagsCapBytes = needBytes;
    }
  }

  _ensureScrubWs(needBytes) {
    if (needBytes <= this.workspaceBytes) {
      return { ptr: this._wsPtr, len: this.workspaceBytes };
    }
    if (needBytes > this._scrubWsBytes) {
      const ptr = this.wasm.allocAligned(needBytes);
      this.wasm.freeAligned(this._scrubWsPtr);
      this._scrubWsPtr = ptr;
      this._scrubWsBytes = needBytes;
    }
    return { ptr: this._scrubWsPtr, len: this._scrubWsBytes };
  }

  scrubScratchBytes(blockBytes = 0, flags = 0) {
    this._assertAlive();
    const uFlags = validateUint32Arg(flags, "flags");
    const effBlk = this._validateScrubBlockBytes(blockBytes);
    const rc =
      this.wasm.exports.cheetah_plan_scrub_scratch_bytes(
        this._planPtr,
        this.shardBytes,
        effBlk,
        uFlags,
        this._metaPtr + 36
      ) | 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      throw new Error(
        `cheetah_plan_scrub_scratch_bytes failed: ${this.wasm.resultString(rc)} (${rc})`
      );
    }
    return this.wasm.dataView.getUint32(this._metaPtr + 36, true) >>> 0;
  }

  witnessGenerate(stripeId = 0n, blockBytes = 0) {
    this._assertAlive();
    const sid = validateUint64StripeId(stripeId);
    if (this.R === 0) {
      throw new Error(
        `cheetah_plan_witness_generate failed: ${this.wasm.resultString(CHEETAH_RESULT.UNSUPPORTED)} (${CHEETAH_RESULT.UNSUPPORTED})`
      );
    }
    const effBlk = this._validateScrubBlockBytes(blockBytes);
    const numBlocks = this.shardBytes / effBlk;
    const tagBytes = this.N * numBlocks * 16;
    if (!Number.isSafeInteger(tagBytes) || tagBytes > MAX_WASM_ALLOC_BYTES) {
      throw new RangeError(`witness tag buffer (${tagBytes} B) exceeds WASM allocation limit`);
    }
    this._ensureTagsBuf(tagBytes);
    const rc =
      this.wasm.exports.cheetah_plan_witness_generate(
        this._planPtr,
        sid,
        this.shardBytes,
        effBlk,
        this._allPtrsPtr,
        this._tagsPtr,
        0,
        0
      ) | 0;
    if (rc !== CHEETAH_RESULT.SUCCESS) {
      throw new Error(`cheetah_plan_witness_generate failed: ${this.wasm.resultString(rc)} (${rc})`);
    }
    const out = new Uint8Array(tagBytes);
    out.set(this.wasm.view(this._tagsPtr, tagBytes));
    return out;
  }

  scrubExtents(stripeId = 0n, tagsInOut = null, flags = 0, blockBytes = 0) {
    this._assertAlive();
    const sid = validateUint64StripeId(stripeId);
    const uFlags = validateUint32Arg(flags, "flags");
    const effBlk = this._validateScrubBlockBytes(blockBytes);
    const numBlocks = this.shardBytes / effBlk;
    const tagBytes = this.N * numBlocks * 16;
    let tagsPtr = 0;
    let tagsWasWasm = false;
    let tagsWasmOff = 0;
    if (tagsInOut !== null && tagsInOut !== undefined) {
      if (!(tagsInOut instanceof Uint8Array)) {
        throw new TypeError("tagsInOut must be a Uint8Array or null");
      }
      if (tagsInOut.buffer.detached) {
        throw new TypeError("tagsInOut is backed by a detached ArrayBuffer");
      }
      if (tagsInOut.byteLength !== tagBytes) {
        throw new RangeError(
          `tagsInOut.byteLength (${tagsInOut.byteLength}) !== expected ${tagBytes}`
        );
      }
      tagsWasWasm = tagsInOut.buffer === this.wasm.memoryBuffer;
      tagsWasmOff = tagsInOut.byteOffset;
      if (tagsWasWasm && this._overlapsSessionInternal(tagsWasmOff, tagBytes)) {
        throw new RangeError("tagsInOut overlaps internal CheetahStripeSession memory");
      }
    }
    const needWs = this.scrubScratchBytes(effBlk, uFlags);
    const ws = this._ensureScrubWs(needWs);
    if (tagsInOut !== null && tagsInOut !== undefined) {
      this._ensureTagsBuf(tagBytes);
      const srcTags = tagsWasWasm ? this.wasm.view(tagsWasmOff, tagBytes) : tagsInOut;
      this.wasm.heapU8.set(srcTags, this._tagsPtr);
      tagsPtr = this._tagsPtr;
    }
    this.wasm.heapU8.fill(0, this._scrubReportPtr, this._scrubReportPtr + 48);
    const rc =
      this.wasm.exports.cheetah_plan_scrub_extents(
        this._planPtr,
        sid,
        this.shardBytes,
        effBlk,
        this._allPtrsPtr,
        tagsPtr,
        uFlags,
        this._scrubReportPtr,
        ws.ptr,
        ws.len
      ) | 0;
    const dv = this.wasm.dataView;
    const report = {
      status: rc,
      blocksTotal: dv.getUint32(this._scrubReportPtr + 0, true) >>> 0,
      blocksVerifiedClean: dv.getUint32(this._scrubReportPtr + 4, true) >>> 0,
      blocksHealed: dv.getUint32(this._scrubReportPtr + 8, true) >>> 0,
      tagsRegenerated: dv.getUint32(this._scrubReportPtr + 12, true) >>> 0,
      uncorrectableBlocks: dv.getUint32(this._scrubReportPtr + 16, true) >>> 0,
      bytesRewritten: dv.getBigUint64(this._scrubReportPtr + 24, true),
      culpritShardMaskLo: dv.getBigUint64(this._scrubReportPtr + 32, true),
      culpritShardCount: dv.getUint32(this._scrubReportPtr + 40, true) >>> 0,
      witnessMode: dv.getUint32(this._scrubReportPtr + 44, true) >>> 0,
    };
    if (
      tagsPtr !== 0 &&
      (rc === CHEETAH_RESULT.SUCCESS || rc === CHEETAH_RESULT.UNCORRECTABLE) &&
      (uFlags & CHEETAH_SCRUB_FLAGS.VERIFY_ONLY) === 0
    ) {
      const dstTags =
        tagsWasWasm && tagsInOut.buffer !== this.wasm.memoryBuffer
          ? this.wasm.view(tagsWasmOff, tagBytes)
          : tagsInOut;
      dstTags.set(this.wasm.view(this._tagsPtr, tagBytes));
    }
    if (rc !== CHEETAH_RESULT.SUCCESS && rc !== CHEETAH_RESULT.UNCORRECTABLE) {
      throw new Error(`cheetah_plan_scrub_extents failed: ${this.wasm.resultString(rc)} (${rc})`);
    }
    return report;
  }

  destroy() {
    if (this._planPtr) {
      this.wasm.exports.cheetah_plan_destroy(this._planPtr);
      this._planPtr = 0;
    }
    this.wasm.freeAligned(this._tagsPtr);
    this._tagsPtr = 0;
    this._tagsCapBytes = 0;
    this.wasm.freeAligned(this._scrubWsPtr);
    this._scrubWsPtr = 0;
    this._scrubWsBytes = 0;
    this.wasm.freeAligned(this._updBufPtr);
    this._updBufPtr = 0;
    this.wasm.freeAligned(this._shardsPtr);
    this._shardsPtr = 0;
    this.wasm.freeAligned(this._wsPtr);
    this._wsPtr = 0;
    this.wasm.freeAligned(this._metaPtr);
    this._metaPtr = 0;
    this._validPtr = 0;
    this._reportPtr = 0;
    this._errIdxPtr = 0;
    this._origPtrsPtr = 0;
    this._recPtrsPtr = 0;
    this._allPtrsPtr = 0;
    this._updArrPtr = 0;
    this._erasedPtr = 0;
  }
}

/** readBytes(filename) returns a BufferSource, or null if the variant is absent. */
export async function loadCheetahWasmAuto(readBytes) {
  for (const tier of ["relaxed_simd128", "simd128", "scalar"]) {
    const bytes = await readBytes("cheetah_" + tier + ".wasm");
    if (bytes != null && WebAssembly.validate(bytes)) {
      return { tier, codec: await loadCheetahWasm(bytes) };
    }
  }
  throw new WebAssembly.CompileError("No compatible Cheetah module");
}
