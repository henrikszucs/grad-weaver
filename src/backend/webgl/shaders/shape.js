// The ops that move elements without calculating, on WebGL (ops/definitions/shape.js): transpose
// and broadcastTo, which read each result element from an offset in the input, slice, and concat,
// which reads its inputs in one draw, choosing the input of each result element (in passes where
// they are more than a draw can read). Every dtype moves as the texels hold it (Glsl.moved): on words,
// the words as they are.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { broadcastSteps, stridesOf } from "../../../ops/reference/util.js";
import { Glsl, offset, ZERO } from "../glsl/index.js";

// A node's inputs and result as source() takes them, in the dtype values move as.
const moved = (glsl, node, value) => ({
    "inputs": node.inputs.map((input) => ({ "count": sizeOf(input.shape), "dtype": glsl.moved })),
    "count": sizeOf(node.output.shape),
    "results": [{ value, "dtype": glsl.moved }]
});

// out[i] = in[offset(i)].
function movedShader(node, steps, target) {
    const glsl = new Glsl(target);
    return glsl.source({ ...moved(glsl, node, `input0_at(${offset(glsl, "i", node.output.shape, steps)})`), "body": [] });
}

export function transposeShader(node, target) {
    const [x] = node.inputs;
    const strides = stridesOf(x.shape);
    // Moving along result dimension d moves along input dimension axes[d].
    const axes = transposeAxes(node.attrs.axes, x.shape.length);
    return movedShader(node, axes.map((axis) => strides[axis]), target);
}

export function broadcastShader(node, target) {
    const [x] = node.inputs;
    return movedShader(node, broadcastSteps(x.shape, node.output.shape), target);
}

export function sliceShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const { axis, start, size } = node.attrs;
    const along = normalizeAxis(axis, x.shape.length);
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    const value = glsl.code`input0_at(${glsl.div("i", part)} * ${whole} + ${start * inner} + ${glsl.mod("i", part)})`;
    return glsl.source({ ...moved(glsl, node, value), "body": [] });
}

// Element i of the result is element (outer, along, inner) of the input whose range along the
// axis holds `along`. A draw reads at most `target.maxTextureUnits` textures (16 on most GPUs;
// a recurrent layer's gradient joins a part per step), so a concat of more inputs is drawn in
// passes of that many, each writing its inputs' ranges of the result and discarding its other
// pixels, which keep what the passes before it wrote.
export function concatPasses(node, target) {
    const along = normalizeAxis(node.attrs.axis, node.output.shape.length);
    const inner = sizeOf(node.output.shape.slice(along + 1));
    const total = node.output.shape[along] * inner;
    // The inputs that hold elements: each one's position, and its range along the axis.
    const parts = [];
    let offsetAlong = 0;
    node.inputs.forEach((input, position) => {
        if (input.shape[along] > 0) {
            parts.push({ position, "start": offsetAlong * inner, "size": input.shape[along] * inner });
        }
        offsetAlong += input.shape[along];
    });
    const units = target.maxTextureUnits ?? Infinity;
    const chunks = [];
    for (let first = 0; first < parts.length; first += units) {
        chunks.push(parts.slice(first, first + units));
    }
    const passes = chunks.map((chunk) => {
        const glsl = new Glsl(target);
        const index = glsl.index;
        const type = glsl.computeOf(glsl.moved);
        const body = [
            `${index} outer = ${glsl.div("i", total)};`,
            `${index} within = ${glsl.mod("i", total)};`,
            `${type} result = ${ZERO[type]};`
        ];
        if (chunks.length > 1) {
            const last = chunk.at(-1);
            body.push(glsl.code`if (within < ${chunk[0].start} || within >= ${last.start + last.size}) {`, "    discard;", "}");
        }
        chunk.forEach(({ start, size }, k) => {
            body.push(`${k === 0 ? "if" : "} else if"} (${glsl.code`within < ${start + size}`}) {`);
            body.push(`    result = input${k}_at(${glsl.code`outer * ${size} + within - ${start}`});`);
        });
        body.push("}");
        const source = glsl.source({
            "inputs": chunk.map(({ position }) => ({ "count": sizeOf(node.inputs[position].shape), "dtype": glsl.moved })),
            "count": sizeOf(node.output.shape),
            body,
            "results": [{ "value": "result", "dtype": glsl.moved }]
        });
        return { source, "inputs": chunk.map(({ position }) => position), "output": "result" };
    });
    return { passes };
}
