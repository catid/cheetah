// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

export declare const CHEETAH_RESULT: {
  readonly SUCCESS: 0;
  readonly NEED_MORE_DATA: -1;
  readonly INVALID_ARGUMENT: -2;
  readonly INVALID_COUNTS: -3;
  readonly INVALID_SIZE: -4;
  readonly BAD_ALIGNMENT: -5;
  readonly WORKSPACE_TOO_SMALL: -6;
  readonly UNSUPPORTED: -7;
  readonly PLATFORM_UNSUPPORTED: -8;
  readonly OUT_OF_MEMORY: -9;
  readonly INTERNAL_ERROR: -10;
  readonly UNCORRECTABLE: -11;
};

/**
 * Wire-format Reed-Solomon engine selector (`CheetahEngine` in `include/cheetah.h`).
 *
 * Warning: explicit engines (`DIRECT`, `GF256_LCH`, `PHILCH16`, `PHILCH32`) use distinct
 * generator matrices for `R >= 3` (and `R == 2, K >= 2`) and are not wire-interchangeable;
 * cooperating encoders and decoders must resolve to the same engine and exact `shardBytes`
 * (prefer `AUTO` unless pinning a specific persisted storage format).
 */
export declare const CHEETAH_ENGINE: {
  readonly AUTO: 0;
  readonly DIRECT: 1;
  readonly GF256_LCH: 2;
  readonly PHILCH16: 3;
  readonly PHILCH32: 4;
};

export declare const CHEETAH_ISA: {
  readonly AUTO: 0;
  readonly SCALAR: 1;
  readonly SSSE3: 2;
  readonly AVX2: 3;
  readonly AVX2_GFNI: 4;
  readonly NEON: 5;
  readonly AVX512_GFNI: 6;
  readonly AVX512: 7;
  readonly NEON_SHA3: 8;
  readonly SVE2: 9;
  readonly WASM_SIMD128: 10;
};

export declare const CHEETAH_NT: {
  readonly AUTO: 0;
  readonly OFF: 1;
  readonly ALWAYS: 2;
};

export declare const CHEETAH_OP: {
  readonly ENCODE: number;
  readonly RECOVER: number;
  readonly VERIFY: number;
  readonly LOCATE: number;
  readonly CORRECT: number;
  readonly UPDATE: number;
  readonly ALL: number;
};

/**
 * Flags for `CheetahStripeSession.recover()`.
 * `PREVALIDATED` skips C's `O(N log N)` pairwise shard-pointer overlap check (always safe on
 * `CheetahStripeSession`, whose internal 64B-pitched shard buffers are disjoint by construction).
 */
export declare const CHEETAH_RECOVER_FLAGS: {
  readonly DATA_ONLY: 0;
  readonly ALL: 1;
  readonly PREVALIDATED: 128;
};

/**
 * Flags for `CheetahStripeSession.correct()`.
 * `PREVALIDATED` skips C's `O(N log N)` pairwise shard-pointer overlap check (safe on
 * `CheetahStripeSession`). `COLLABORATIVE_IRS` opts into multi-lane IRS decoding beyond
 * `floor((R - s) / 2)` up to `e <= R - s - 1` random multi-byte corruptions.
 */
export declare const CHEETAH_CORRECT_FLAGS: {
  readonly DATA_ONLY: 0;
  readonly ALL: 1;
  readonly COLLABORATIVE_IRS: 4;
  readonly PREVALIDATED: 128;
};

/**
 * Flags for `CheetahStripeSession.scrubExtents()` (`include/cheetah/scrub.h`).
 * Warning: tagless Mode B (`tagsInOut = null`) promotes `1 <= |S| <= R - 1` suspect shards by
 * default (`>= 1` spare parity check). `ALLOW_UNVERIFIED_R_PROMOTION` opts into full `|S| == R`
 * promotion with `0` spare parity equations.
 */
export declare const CHEETAH_SCRUB_FLAGS: {
  readonly NONE: 0;
  readonly VERIFY_ONLY: 1;
  readonly DATA_ONLY: 2;
  readonly ALLOW_UNVERIFIED_R_PROMOTION: 4;
};

export declare const CHEETAH_REPORT_TRUNCATED = 1;
export declare const CHEETAH_SPIN_HOLD_OFF = 0xffffffff;

export declare const CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES = 4096;
export declare const CHEETAH_SCRUB_MIN_BLOCK_BYTES = 64;
export declare const CHEETAH_SCRUB_MAX_BLOCK_BYTES = 0x40000000;

export interface CheetahScrubResult {
  status: number;
  blocksTotal: number;
  blocksVerifiedClean: number;
  blocksHealed: number;
  tagsRegenerated: number;
  uncorrectableBlocks: number;
  bytesRewritten: bigint;
  culpritShardMaskLo: bigint;
  culpritShardCount: number;
  witnessMode: number;
}

export declare const CHEETAH_ALIGNMENT = 64;

export interface CheetahStripeOptions {
  /** Wire-format engine policy (default: `CHEETAH_ENGINE.AUTO`). */
  engine?: number;
  /** SIMD backend override (default: `CHEETAH_ISA.AUTO`). */
  cpuIsa?: number;
  /** Worker count (`CheetahOptions.num_threads`; default `1`; freestanding WASM executes `1T`). */
  numThreads?: number;
  /** Worker spin-hold window in microseconds (`CheetahOptions.spin_hold_us`; default `0`). */
  spinHoldUs?: number;
  /** Non-temporal store policy (default: `CHEETAH_NT.AUTO`). */
  ntPolicy?: number;
  /** Expected shard size hint (`CheetahOptions.hint_shard_bytes`; defaults to session `shardBytes`). */
  hintShardBytes?: number;
  /** Optional 32-bit WASM `CheetahThreadPool*` pointer (`0` / `null` = none). */
  pool?: number | null;
  /** Maximum incremental `updateParity` batch capacity (default: `min(K, 16)`). */
  maxUpdates?: number;
}

export interface CheetahErrorResult {
  ok: boolean;
  status: number;
  numErrors: number;
  numErasures: number;
  maxLocations: number;
  flagsOut: number;
  truncated: boolean;
  errorIndices: number[];
}

export interface CheetahParityUpdateInput {
  originalIndex: number;
  oldData?: Uint8Array | null;
  newData: Uint8Array;
}

export declare class CheetahWasmModule {
  constructor(instance: WebAssembly.Instance, module: WebAssembly.Module);
  readonly instance: WebAssembly.Instance;
  readonly module: WebAssembly.Module;
  readonly exports: WebAssembly.Exports;
  readonly memoryBuffer: ArrayBuffer;
  readonly heapU8: Uint8Array;
  readonly dataView: DataView;
  view(ptr: number, len: number): Uint8Array;
  allocAligned(bytes: number): number;
  freeAligned(ptr: number): void;
  detectedIsa(): number;
  resultString(rc: number): string;
  engineName(engine: number): string;
  isaName(isa: number): string;
  createStripe(
    originalCount: number,
    recoveryCount: number,
    shardBytes: number,
    options?: CheetahStripeOptions
  ): CheetahStripeSession;
}

export declare function loadCheetahWasm(
  source: string | URL | Response | ArrayBuffer | Uint8Array
): Promise<CheetahWasmModule>;

export declare class CheetahStripeSession {
  constructor(
    wasm: CheetahWasmModule,
    K: number,
    R: number,
    shardBytes: number,
    options?: CheetahStripeOptions
  );
  readonly wasm: CheetahWasmModule;
  readonly K: number;
  readonly R: number;
  readonly N: number;
  readonly shardBytes: number;
  readonly shardPitch: number;
  readonly maxUpdates: number;
  readonly workspaceBytes: number;
  readonly engine: number;
  readonly isa: number;
  readonly numThreads: number;
  readonly engineDetail: string;
  readonly granularity: number;
  shardView(idx: number): Uint8Array;
  erasedMaskView(): Uint8Array;
  encode(): void;
  /**
   * Recover erased shards in place using `erasedMaskView()`.
   * Defaults `flags` to `CHEETAH_RECOVER_FLAGS.ALL` (`1`) so in-place parity shards remain
   * consistent for subsequent `verify()` / `scrubExtents()` calls.
   */
  recover(flags?: number): void;
  verify(): boolean;
  /**
   * Read-only bounded-distance error locator (`2*e + s <= R`).
   * `maxLocations` defaults to `this.N`; when `numErrors > maxLocations`, `flagsOut` has
   * `CHEETAH_REPORT_TRUNCATED` (`1`) set and `truncated` is `true`.
   */
  locate(hasErasures?: boolean, maxLocations?: number): CheetahErrorResult;
  /**
   * Atomic in-place errors-and-erasures healing (`2*e + s <= R`, or IRS with `COLLABORATIVE_IRS`).
   * Defaults `flags` to `CHEETAH_CORRECT_FLAGS.ALL` (`1`) to keep in-place session parity shards
   * consistent; `maxLocations` defaults to `this.N`.
   */
  correct(flags?: number, hasErasures?: boolean, maxLocations?: number): CheetahErrorResult;
  updateParity(updates: CheetahParityUpdateInput[]): void;
  scrubScratchBytes(blockBytes?: number, flags?: number): number;
  /** Generate 128-bit domain-separated sub-block witness tags (prefer `bigint` for full 64-bit `stripeId`). */
  witnessGenerate(stripeId?: bigint | number, blockBytes?: number): Uint8Array;
  /** Scrub and heal sub-block silent bit-rot (Mode A when `tagsInOut` is a `Uint8Array`, tagless Mode B when `null`). */
  scrubExtents(
    stripeId?: bigint | number,
    tagsInOut?: Uint8Array | null,
    flags?: number,
    blockBytes?: number
  ): CheetahScrubResult;
  destroy(): void;
}

/** Return null from readBytes for a tier that is not installed. */
export function loadCheetahWasmAuto(
  readBytes: (filename: string) => ArrayBuffer | Uint8Array | null | PromiseLike<ArrayBuffer | Uint8Array | null>
): Promise<{ tier: "relaxed_simd128" | "simd128" | "scalar"; codec: CheetahWasmModule }>;
