// What turns shaders into kernels of the WebGL backends: a kernel that draws fragment shaders in
// turn, one that draws one, and the generator's kernel of a fused element-wise group. Kernels
// draw at once, in order; the device's submit() checks the work and resolves its reads.

import { sizeOf } from "../../../core/graph/shape.js";
import { supports } from "../dtypes.js";
import { elementwiseShaders } from "../glsl/index.js";

// The WebGL version of each backend.
export const VERSIONS = { "webgl2": 2, "webgl": 1 };

/**
 * A kernel of `op` on a WebGL backend that draws several fragment shaders in turn.
 * `build(node, target)` returns { passes: [{ source, inputs, output }], scratch, constants }: each
 * pass reads the textures named in `inputs` (indices of the node's inputs, "scratch", or
 * "constant0", "constant1", ...: the kernel's `constants`, [{ values, dtype }], none by default,
 * which the plan writes to textures once) as its samplers input0, input1, ..., and draws into
 * `output`, "result" or "scratch" (or several, an array,
 * through draw buffers, as many as `target.maxDrawBuffers`); `scratch` is how many
 * float32 values the kernel's own texture holds, which the plan allocates (0: none), or, with
 * `packed: true`, how many texels of four float32 values (scratchLayout { packed: true }). A
 * kernel whose draws write one texture of its own and read it in the next has several:
 * `scratch` is then [{ count, packed }, ...], and passes name them "scratch0", "scratch1", ...
 * - dtypes:   the dtypes it handles (default: every dtype whose result the backend calculates
 *             exactly, supports() in dtypes.js)
 * - cost:     its cost estimate for a node, for kernel selection
 * - supports: where it can run (node, device), if not everywhere
 */
export function passesKernel(backend, op, build, { dtypes = (dtype) => supports(op, dtype, VERSIONS[backend]), cost, "supports": where } = {}) {
    return {
        op,
        backend,
        dtypes,
        ...(cost ? { cost } : {}),
        ...(where ? { "supports": where } : {}),
        "create": (node, device) => {
            if (sizeOf(node.output.shape) === 0) {
                return { "run": () => undefined };
            }
            const { passes, scratch, packed = false, constants = [] } = build(node, device.target);
            const label = `${op} [${node.output.shape.join(", ")}]`;
            const prepared = passes.map((pass, index) => ({
                ...pass,
                "program": device.program(pass.source, pass.inputs.length, passes.length === 1 ? label : `${label}, pass ${index + 1} of ${passes.length}`)
            }));
            const bytesOf = (part) => (part.packed ? 16 * part.count : device.byteLength("float32", part.count));
            const parts = Array.isArray(scratch) ? scratch.map((part) => ({ "byteLength": bytesOf(part), "packed": part.packed ?? false })) : null;
            return {
                "run": (inputs, output, own, kept = []) => {
                    const textureOf = (name) => {
                        if (name === "result") {
                            return output.data;
                        }
                        if (typeof name === "number") {
                            return inputs[name].data;
                        }
                        if (name.startsWith("constant")) {
                            return kept[Number(name.slice(8))].data;
                        }
                        return parts ? own.parts[Number(name.slice(7))] : own;
                    };
                    for (const { program, inputs: read, output: written } of prepared) {
                        device.draw(program, read.map(textureOf), (Array.isArray(written) ? written : [written]).map(textureOf));
                    }
                },
                constants,
                ...(parts
                    ? { "scratch": parts.reduce((sum, part) => sum + part.byteLength, 0), "scratchLayout": { parts } }
                    : { "scratch": packed ? 16 * scratch : device.byteLength("float32", scratch), ...(packed ? { "scratchLayout": { "packed": true } } : {}) })
            };
        }
    };
}

/**
 * A kernel of `op` that draws one fragment shader, which reads the node's inputs, then its
 * constants: `shader(node, target)` returns its source, or { source, constants }, constants as
 * passesKernel()'s. Options as passesKernel()'s.
 */
export function shaderKernel(backend, op, shader, options) {
    return passesKernel(backend, op, (node, target) => {
        const made = shader(node, target);
        const { source, constants = [] } = typeof made === "string" ? { "source": made } : made;
        const inputs = [...node.inputs.map((_, index) => index), ...constants.map((_, k) => `constant${k}`)];
        return { "passes": [{ source, inputs, "output": "result" }], "scratch": 0, constants };
    }, options);
}

// The kernel generator: the shaders of a fused group of element-wise instructions, each drawing
// some of its outputs (as many as the device draws at once).
export function emitElementwise(group, values, shapes, device) {
    const { shaders, count } = elementwiseShaders(group, values, shapes, device.target);
    if (count === 0) {
        return { "run": () => undefined };
    }
    const label = `fused(${group.members.map((member) => member.op).join(", ")})`;
    const draws = shaders.map(({ source, outputs }) => ({ "program": device.program(source, group.inputs.length, label), outputs }));
    return {
        "run": (inputs, outputs) => {
            for (const draw of draws) {
                device.draw(draw.program, inputs, draw.outputs.map((position) => outputs[position]));
            }
        }
    };
}
