// The layout of a model file, "model.gw", and how values are stored in it, shared by the
// writer (writer.js) and the reader (reader.js). See "Saving, loading and export" in
// docs/plans/2026-11-27-core-architecture.md.

import { castValues, getDType } from "../../core/dtype/index.js";

// Layout: the 8 bytes "GWMODEL\n", the length of the header as a 32-bit little-endian
// integer, the header as UTF-8 JSON, then the values of the variables one after another, at
// the offsets the header gives (counted from the end of the header). The header comes first
// and says how long everything is, so a file is written and read as a stream, and it is
// checked before anything is allocated for it.
//
// Header:
// { format, library, version,
//   graph:     the saved part of the model's graph (core/graph/serialize.js)
//   model:     which of its nodes are outputs, losses and metrics (saveParts() in
//              model/build/saved.js)
//   optimizer: the settings of a built-in optimizer, or null (optimizerSettings())
//   training:  { step, epoch, rateScale }: only in checkpoints; without rateScale (what the
//              optimizer's learning rate is multiplied by) it is 1
//   variables: [{ name, role, dtype, shape, offset, byteLength }] }
// Roles: "weight": every variable the graph keeps, except metric accumulators, in its own
// dtype: a narrow weight is saved narrow, as every forward pass used it. Checkpoints also hold
// "master": the masters of narrow weights, and "optimizer": the optimizer's state. A scaled
// weight (core/dtype/scaled.js) has no "weight": a model file holds its codes and scales as two
// variables of their own, a checkpoint its master alone.
// Values are stored as their dtype stores them: packed codes for a packed dtype, typed-array
// bytes for a native one, little-endian.
//
// Formats: 1, and 2 for a model whose `model` has `predictions` (what predict() gives in place of
// an output: decision 12 of docs/plans/done/2026-12-12-model-formats.md), so that a reader that knows
// format 1 alone refuses such a file rather than predicting the outputs. A file without
// predictions is still written as format 1, which every reader reads. 3 for a model whose `model`
// has `phases` (several training steps, build/phases.js; its header has `optimizers`, one per phase).
// 4 where one of the phases has `every` (it runs on some of a cycle's batches, phase-cycle.js), so
// that a reader of format 3, which would run every phase on every batch, refuses the file. 5 for a
// model that writes one of several inputs (its decoding has `held`: build/held.js), so that a
// reader of format 4, which would feed the decoding pass the input written alone, refuses it.
/**
 * The error for a model file whose contents are not what they should be: "The model file is
 * damaged: <what>." A TypeError, or `Type` (RangeError for sizes and positions).
 */
export function damaged(what, Type = TypeError, options = undefined) {
    return new Type(`The model file is damaged: ${what}.`, options);
}

export const MODEL_FILE = "model.gw";
export const MODEL_FORMAT = 5;

/**
 * The format a file of this header is written as: 5 with held inputs, 4 with a phase's `every`,
 * 3 with phases, 2 with predictions, else 1.
 */
export function formatFor(header) {
    const { phases, predictions, decoding } = header.model ?? {};
    if (decoding?.held !== undefined) {
        return 5;
    }
    if (phases !== undefined) {
        return Array.isArray(phases) && phases.some((phase) => phase?.every !== undefined) ? 4 : 3;
    }
    return predictions === undefined ? 1 : 2;
}

// "GWMODEL\n"
export const MAGIC = [0x47, 0x57, 0x4d, 0x4f, 0x44, 0x45, 0x4c, 0x0a];

// The roles of a variable's values in a file (see above).
export const ROLES = new Set(["weight", "master", "optimizer"]);

// Typed arrays use the byte order of the platform; the format is little-endian, which every
// platform GradWeaver runs on is.
const LITTLE_ENDIAN = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;
export function requireLittleEndian() {
    if (!LITTLE_ENDIAN) {
        throw new Error("Saving and loading models needs a little-endian platform.");
    }
}

// The bytes that `count` values of a dtype take in a file.
export function byteLengthOf(dtype, count) {
    const resolved = getDType(dtype);
    return resolved.packed ? resolved.packed.byteLength(count) : count * resolved.array.BYTES_PER_ELEMENT;
}

// Values (in the dtype's typed array) as the bytes a file holds.
export function encodeValues(values, dtype) {
    const resolved = getDType(dtype);
    if (resolved.packed) {
        return resolved.packed.encode(values);
    }
    const typed = values.constructor === resolved.array ? values : castValues(values, resolved.name);
    return new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
}

// The bytes of `count` values as values in the dtype's typed array. `bytes` starts at the
// beginning of a buffer of its own (see byte-reader.js), so a typed array can be made on it.
export function decodeValues(bytes, dtype, count) {
    const resolved = getDType(dtype);
    if (resolved.packed) {
        return resolved.packed.decode(bytes, count);
    }
    const values = new resolved.array(bytes.buffer, bytes.byteOffset, count);
    // A boolean is always 0 or 1, whatever the bytes say.
    return resolved.kind === "bool" ? castValues(values, "bool") : values;
}
