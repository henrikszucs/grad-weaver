// A small assembler of WebAssembly text, for the "wasm" backend's kernels (see "Writing the
// modules" in docs/plans/done/2026-11-30-webassembly-backend.md). It takes only the subset of the
// text format the kernels use, and only the instructions of its table (opcodes.js): a module of
// functions, function imports and at most one memory import, shared or not; named or numbered
// params, locals, labels and functions; instructions in folded form only. Anything else is an error that says what and
// where.

import { assembleModule } from "./module.js";
import { parse } from "./parse.js";

// The bytes of the module that `text` describes.
export function assemble(text) {
    return assembleModule(parse(text));
}

// Compiled modules by their text, so that each kernel compiles once per process: the oldest are
// dropped beyond a limit, so that building many models does not keep every module (a device
// keeps those it runs).
const compiled = new Map();
const COMPILED_LIMIT = 512;

// The WebAssembly.Module of `text`, compiled on its first use.
export function compileModule(text) {
    let module = compiled.get(text);
    if (module === undefined) {
        module = new WebAssembly.Module(assemble(text));
        if (compiled.size >= COMPILED_LIMIT) {
            compiled.delete(compiled.keys().next().value);
        }
        compiled.set(text, module);
    }
    return module;
}
