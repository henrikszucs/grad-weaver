// The types that several namespaces use: tensor shapes, dtype names, typed arrays, and what
// saving and loading a model pass around. src/index.d.ts exports them by name at the top level.

/// <reference lib="esnext.float16" />

import { dtypes } from "./dtypes.js";

/** Dimensions of a tensor. In layer options and loader results the batch dimension is left out. */
export type Shape = number[];

/**
 * Name of a data type.
 * - Standard formats: "float16" (needs a runtime with Float16Array), "float32" (the default),
 *   "float64", the 8, 16 and 32-bit integers, and "bool". 64-bit integers are not supported.
 * - Industry formats: "fp4_e2m1", "fp8_e4m3", "fp8_e5m2", "bfloat16".
 * - Any other size is described with `dtypes.Integer`, `dtypes.Float` or `dtypes.Codebook`.
 *   Such a dtype also has a name that states its layout, which can be used directly:
 *   "int5", "uint13", "float6_e3m2", "float16_e5m10_ieee", "float8_e4m3_nan".
 */
export type DType =
    | "float16"
    | "float32"
    | "float64"
    | "int8"
    | "int16"
    | "int32"
    | "uint8"
    | "uint16"
    | "uint32"
    | "bool"
    | "fp4_e2m1"
    | "fp8_e4m3"
    | "fp8_e5m2"
    | "bfloat16"
    | `int${number}`
    | `uint${number}`
    | `float${number}_e${number}m${number}`
    | `float${number}_e${number}m${number}_ieee`
    | `float${number}_e${number}m${number}_nan`
    | (string & {});

/** A dtype is accepted as its name or as a `dtypes` object. */
export type DTypeLike = DType | dtypes.DType;

/** Each typed array implies the dtype of the same name. For "bool", pass the dtype with a Uint8Array. */
export type TypedArray =
    | Float16Array
    | Float32Array
    | Float64Array
    | Int8Array
    | Uint8Array
    | Int16Array
    | Uint16Array
    | Int32Array
    | Uint32Array;

/**
 * Receives a saved model piece by piece, in order. `file` names the file the chunk belongs
 * to ("model.gw" for the native format). Saving waits for a returned Promise.
 */
export type ChunkCallback = (chunk: Uint8Array, file: string) => void | Promise<void>;

/**
 * Where a file is read from: its bytes; a Blob, read a slice at a time where its parts are, so
 * that a file of several GB is never one buffer (a browser's `File`, Node's
 * `fs.openAsBlob(path)`, Bun's `Bun.file(path)`); a stream (such as `fetch(url).body`); or an
 * async iterable of chunks (such as a Node file stream). Files are read front to back, each
 * tensor handed on as it is read; the bytes of tensors no one asked for are passed over (a
 * Blob's without being read).
 */
export type ModelSource = Uint8Array | Blob | ReadableStream<Uint8Array> | AsyncIterable<Uint8Array>;
