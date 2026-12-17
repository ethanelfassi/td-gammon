/* tslint:disable */
/* eslint-disable */

export class WasmEngine {
    free(): void;
    [Symbol.dispose](): void;
    analyze_game_json(game_json: string): string;
    apply_bot_step(): string;
    apply_human_turn(turn_idx: number): string;
    export_game_json(): string;
    get_state(): string;
    load_weights(bytes: Uint8Array | number[]): void;
    constructor();
    new_game(mode: string, white_agent: string, black_agent: string, seed: bigint): string;
    roll_dice(): string;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmengine_free: (a: number, b: number) => void;
    readonly wasmengine_analyze_game_json: (a: number, b: number, c: number) => [number, number, number, number];
    readonly wasmengine_apply_bot_step: (a: number) => [number, number, number, number];
    readonly wasmengine_apply_human_turn: (a: number, b: number) => [number, number, number, number];
    readonly wasmengine_export_game_json: (a: number) => [number, number, number, number];
    readonly wasmengine_get_state: (a: number) => [number, number];
    readonly wasmengine_load_weights: (a: number, b: number, c: number) => [number, number];
    readonly wasmengine_new: () => number;
    readonly wasmengine_new_game: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: bigint) => [number, number];
    readonly wasmengine_roll_dice: (a: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
