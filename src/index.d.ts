/**
 * GradWeaver public API.
 *
 * Conventions that hold everywhere:
 * - Every class is created with `new` and takes one options object (after their data: a Tensor
 *   its values and shape, a Dataset its loader, an error its message).
 * - Anything that touches a device returns a Promise.
 * - Options have defaults wherever a sensible one exists; only what defines the object is required.
 * - Tensors and models hold device memory: free them with `dispose()` or a `using` declaration.
 * - Layers, losses, metrics, activations and regularizers are all written with the same op builder
 *   (`ops.OpBuilder`), so custom ones run on every backend.
 *
 * The API is one object, the default export: `import gw from "gradweaver"`. Every namespace is
 * a named export as well: `import { layers } from "gradweaver"`. With `require("gradweaver")`,
 * the namespaces are properties of the result.
 */

// This file assembles the API. Each namespace is one `export namespace` block in a file of its
// own in types/, re-exported here by name, and the types that several namespaces use are in
// types/shared.d.ts. Keep each namespace in one block: TypeScript then names its types through
// the package (`import("gradweaver").layers.Dense`) when it writes a user's declaration files.
// Members at the top level of a file in types/, which the package's `exports` does not make
// importable, have no such name.

import { activations } from "./types/activations.js";
import { backend } from "./types/backend.js";
import { compiler } from "./types/compiler.js";
import { data } from "./types/data.js";
import { dtypes } from "./types/dtypes.js";
import { errors } from "./types/errors.js";
import { initializers } from "./types/initializers.js";
import { layers } from "./types/layers.js";
import { losses } from "./types/losses.js";
import { metrics } from "./types/metrics.js";
import { model } from "./types/model.js";
import { ops } from "./types/ops.js";
import { optimizers } from "./types/optimizers.js";
import { precision } from "./types/precision.js";
import { regularizers } from "./types/regularizers.js";

export type { ChunkCallback, DType, DTypeLike, ModelSource, Shape, TypedArray } from "./types/shared.js";

export { activations, backend, compiler, data, dtypes, errors, initializers, layers, losses, metrics, model, ops, optimizers, precision, regularizers };

export interface MemoryInfo {
    /** Live tensors owned by user code. */
    tensors: number;
    /**
     * Bytes in use per resource id; "host" is JavaScript memory. For another instance's resource
     * ("remote"), what this instance's models hold there, as its last answer said.
     */
    bytes: Record<string, number>;
}

export const version: string;

/** Reports live tensors and memory in use. */
export function memory(): MemoryInfo;

declare const gw: {
    version: string;
    /** Reports live tensors and memory in use. */
    memory(): MemoryInfo;
    backend: typeof backend;
    data: typeof data;
    dtypes: typeof dtypes;
    ops: typeof ops;
    activations: typeof activations;
    initializers: typeof initializers;
    regularizers: typeof regularizers;
    layers: typeof layers;
    losses: typeof losses;
    metrics: typeof metrics;
    optimizers: typeof optimizers;
    model: typeof model;
    compiler: typeof compiler;
    precision: typeof precision;
    errors: typeof errors;
};

export default gw;
