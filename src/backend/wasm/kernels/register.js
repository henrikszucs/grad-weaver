// What the "wasm" kernels share: the dtypes they calculate in, WebAssembly's f32x4 and f64x2
// lanes; the checks of their supports(); and their registration.

import { registerKernel } from "../../kernels.js";

export const DTYPES = ["float32", "float64"];
// The bytes of a value of each of DTYPES.
export const SIZES = { "float32": 4, "float64": 8 };
// What they declare of them (backend/kernel-dtypes.js): sums in doubles, as the "js" kernels'.
// So a packed float that the host holds in float32 runs on them too, cast around.
const ENTRIES = [{ "storage": "float32", "accumulate": "float64" }, "float64"];

/**
 * True if a node's result is in one of DTYPES and its inputs too, in the same: those at the
 * indices in `others` in the dtype given there instead (attention's mask, a bool).
 */
export function sameDType(node, others = {}) {
    const { dtype } = node.output;
    return DTYPES.includes(dtype) && node.inputs.every((input, index) => input.dtype === (others[index] ?? dtype));
}

// True if every shape of a node is known: supports() is asked also while a step compiles, when
// the batch dimension is not a number yet.
export function knownShapes(node) {
    return [node.output, ...node.inputs].every((value) => value.shape.every((dimension) => typeof dimension === "number"));
}

/**
 * Registers the kernel "wasm.<op>.<variant>" of DTYPES: { supports(node), create(node, device) }.
 * It costs 0.1, less than the "js" kernels (0.25), on one thread or several, so that kernel
 * selection prefers it where supports() takes the node.
 */
export function registerWasmKernel(op, variant, { supports, create }) {
    registerKernel({ op, "backend": "wasm", "name": `wasm.${op}.${variant}`, "dtypes": ENTRIES, supports, "cost": () => 0.1, create });
}
