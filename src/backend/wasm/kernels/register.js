// What the "wasm" kernels share: the dtypes they calculate in, WebAssembly's f32x4 and f64x2
// lanes; the checks of their supports(); their registration; and their modules' instances.

import { sumsInFloat32 } from "../../../ops/definitions/linalg.js";
import { compileModule } from "../assembler/index.js";
import { FLOAT_DTYPES } from "../../js/kernels/dtypes.js";
import { kernelNode, registerKernel, selectKernel } from "../../kernels.js";
import { kernelTogether } from "../together.js";

const DTYPES = ["float32", "float64"];
// The bytes of a value of each of DTYPES.
export const SIZES = { "float32": 4, "float64": 8 };

/**
 * True if a node's result is in one of DTYPES and its inputs too, in the same: those at the
 * indices in `others` in the dtype given there instead (attention's mask, a bool).
 */
export function sameDType(node, others = {}) {
    const { dtype } = node.output;
    return DTYPES.includes(dtype) && node.inputs.every((input, index) => input.dtype === (others[index] ?? dtype));
}

/**
 * True if a product or convolution sums as these kernels do: not a node taken as float64 (a wide
 * packed float, whose values the host holds in doubles) that sums in float32, which only the "js"
 * kernels do in doubles' arrays.
 */
export const sumsAsHeld = (node) => node.stored === undefined || node.output.dtype !== "float64" || !sumsInFloat32(node.attrs, node.stored);

// True if every shape of a node is known: supports() is asked also while a step compiles, when
// the batch dimension is not a number yet.
export function knownShapes(node) {
    return [node.output, ...node.inputs].every((value) => value.shape.every((dimension) => typeof dimension === "number"));
}

/**
 * Registers the kernel "wasm.<op>.<variant>" of DTYPES: { supports(node), create(node, device) }.
 * It costs 0.1, less than the "js" kernels (0.25), on one thread or several, so that kernel
 * selection prefers it where supports() takes the node. What it declares of the dtypes
 * (backend/kernel-dtypes.js) is what the "js" kernels of floats declare, sums in doubles: so a
 * packed float that the host holds in float32 runs on it too, cast around. Its run() is given
 * its operands in one memory of the device (../together.js), whichever they are in, and gives
 * its job the key of the module's instances there (device.keyFor()). Where its operands cannot
 * be in one memory, the "js" kernel of the node computes the call (jsKernel()).
 */
export function registerWasmKernel(op, variant, { supports, create }) {
    const made = (node, device) => {
        const kernel = create(node, device);
        return { ...kernel, "run": kernelTogether(device, kernel.run, jsKernel(node, device)) };
    };
    registerKernel({ op, "backend": "wasm", "name": `wasm.${op}.${variant}`, "dtypes": FLOAT_DTYPES, supports, "cost": () => 0.1, "create": made });
}

/**
 * run(inputs, output) of the "js" backend's kernel for a node, which a "wasm" kernel's call is
 * computed by where its operands cannot be in one WebAssembly memory: bit for bit the same
 * results, from typed arrays wherever they are. Made when first needed, with scratch memory of
 * its own if it asks for some.
 */
function jsKernel(node, device) {
    let kernel = null;
    let scratch;
    return (inputs, output) => {
        if (kernel === null) {
            const chosen = selectKernel(node, "js", device);
            kernel = chosen.create(kernelNode(chosen, node, device), device);
            const bytes = kernel.scratch ?? 0;
            scratch = bytes > 0 ? new Uint8Array(device.shared ? new SharedArrayBuffer(bytes) : bytes) : undefined;
        }
        return kernel.run(inputs, output, scratch, []);
    };
}

/**
 * The key of a device's instances (device.instanceKey()) of the module whose text `makeText`
 * gives for `variant`, on the device's first memory, shared or not; a kernel that runs takes
 * the key for the memory of its operands from it (device.keyFor()).
 */
export const moduleKey = (device, makeText, variant) => device.instanceKey(compileModule(makeText({ ...variant, "shared": device.shared })));
