// What turns shaders into kernels of the WebGL backends: a kernel that draws one fragment shader,
// and the generator's kernel of a fused element-wise group. Kernels draw at once, in order; the
// device's submit() checks the work and resolves its reads.

import { sizeOf } from "../../../core/graph/shape.js";
import { supports } from "../dtypes.js";
import { elementwiseShaders } from "../glsl/index.js";

// The WebGL version of each backend.
export const VERSIONS = { "webgl2": 2, "webgl": 1 };

/**
 * A kernel of `op` on a WebGL backend that draws one fragment shader, which reads the node's
 * inputs: `shader(node, target)` returns its source.
 * - dtypes: the dtypes it handles (default: every dtype whose result the backend calculates
 *           exactly, supports() in dtypes.js)
 */
export function shaderKernel(backend, op, shader, { dtypes = (dtype) => supports(op, dtype, VERSIONS[backend]) } = {}) {
    return {
        op,
        backend,
        dtypes,
        "create": (node, device) => {
            if (sizeOf(node.output.shape) === 0) {
                return { "run": () => undefined };
            }
            const program = device.program(shader(node, device.target), node.inputs.length);
            return {
                "run": (inputs, output) => device.draw(program, inputs.map((input) => input.data), [output.data])
            };
        }
    };
}

// The kernel generator: the shaders of a fused group of element-wise instructions, each drawing
// some of its outputs (as many as the device draws at once).
export function emitElementwise(group, values, shapes, device) {
    const { shaders, count } = elementwiseShaders(group, values, shapes, device.target);
    if (count === 0) {
        return { "run": () => undefined };
    }
    const draws = shaders.map(({ source, outputs }) => ({ "program": device.program(source, group.inputs.length), outputs }));
    return {
        "run": (inputs, outputs) => {
            for (const draw of draws) {
                device.draw(draw.program, inputs, draw.outputs.map((position) => outputs[position]));
            }
        }
    };
}
