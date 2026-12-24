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

export declare const CHEETAH_RECOVER_FLAGS: {
  readonly DATA_ONLY: 0;
  readonly ALL: 1;
  readonly PREVALIDATED: 128;
};

export declare const CHEETAH_CORRECT_FLAGS: {
  readonly DATA_ONLY: 0;
  readonly ALL: 1;
  readonly COLLABORATIVE_IRS: 4;
  readonly PREVALIDATED: 128;
};

export declare const CHEETAH_SCRUB_FLAGS: {
  readonly NONE: 0;
  readonly VERIFY_ONLY: 1;
  readonly DATA_ONLY: 2;
  readonly ALLOW_UNVERIFIED_R_PROMOTION: 4;
};

export declare const CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES = 4096;
export declare const CHEETAH_SCRUB_MIN_BLOCK_BYTES = 64;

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
  engine?: number;
  cpuIsa?: number;
  ntPolicy?: number;
  maxUpdates?: number;
}

export interface CheetahErrorResult {
  ok: boolean;
  status: number;
  numErrors: number;
  numErasures: number;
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
  readonly engineDetail: string;
  readonly granularity: number;
  shardView(idx: number): Uint8Array;
  erasedMaskView(): Uint8Array;
  encode(): void;
  recover(flags?: number): void;
  verify(): boolean;
  locate(hasErasures?: boolean): CheetahErrorResult;
  correct(flags?: number, hasErasures?: boolean): CheetahErrorResult;
  updateParity(updates: CheetahParityUpdateInput[]): void;
  scrubScratchBytes(blockBytes?: number, flags?: number): number;
  witnessGenerate(stripeId?: bigint | number, blockBytes?: number): Uint8Array;
  scrubExtents(
    stripeId?: bigint | number,
    tagsInOut?: Uint8Array | null,
    flags?: number,
    blockBytes?: number
  ): CheetahScrubResult;
  destroy(): void;
}
