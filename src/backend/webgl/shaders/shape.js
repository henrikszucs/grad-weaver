// The ops that move elements without calculating, on WebGL (ops/definitions/shape.js): transpose
// and broadcastTo, which read each result element from an offset in the input, slice, and concat,
// which reads all of its inputs in one draw (a draw cannot write part of a texture), choosing the
// input of each result element.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { broadcastSteps, stridesOf } from "../../../ops/reference/util.js";
import { Glsl, inputsOf, offset } from "../glsl/index.js";

// out[i] = in[offset(i)].
function gatherShader(node, steps, target) {
    const glsl = new Glsl(target);
    return glsl.source({
        "inputs": inputsOf(node),
        "count": sizeOf(node.output.shape),
        "body": [],
        "results": [{ "value": `input0_at(${offset(glsl, "i", node.output.shape, steps)})`, "dtype": node.output.dtype }]
    });
}

export function transposeShader(node, target) {
    const [x] = node.inputs;
    const strides = stridesOf(x.shape);
    // Moving along result dimension d moves along input dimension axes[d].
    const axes = transposeAxes(node.attrs.axes, x.shape.length);
    return gatherShader(node, axes.map((axis) => strides[axis]), target);
}

export function broadcastShader(node, target) {
    const [x] = node.inputs;
    return gatherShader(node, broadcastSteps(x.shape, node.output.shape), target);
}

export function sliceShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const { axis, start, size } = node.attrs;
    const along = normalizeAxis(axis, x.shape.length);
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    return glsl.source({
        "inputs": inputsOf(node),
        "count": sizeOf(node.output.shape),
        "body": [],
        "results": [{ "value": glsl.code`input0_at(${glsl.div("i", part)} * ${whole} + ${start * inner} + ${glsl.mod("i", part)})`, "dtype": node.output.dtype }]
    });
}

// Element i of the result is element (outer, along, inner) of the input whose range along the
// axis holds `along`.
export function concatShader(node, target) {
    const glsl = new Glsl(target);
    const along = normalizeAxis(node.attrs.axis, node.output.shape.length);
    const inner = sizeOf(node.output.shape.slice(along + 1));
    const total = node.output.shape[along] * inner;
    const index = glsl.index;
    const body = [
        `${index} outer = ${glsl.div("i", total)};`,
        `${index} within = ${glsl.mod("i", total)};`,
        "float result = 0.0;"
    ];
    let offsetAlong = 0;
    node.inputs.forEach((input, j) => {
        const part = input.shape[along] * inner;
        if (part === 0) {
            return;
        }
        const condition = glsl.code`within < ${offsetAlong * inner + part}`;
        body.push(`${offsetAlong === 0 ? "if" : "} else if"} (${condition}) {`);
        body.push(`    result = input${j}_at(${glsl.code`outer * ${part} + within - ${offsetAlong * inner}`});`);
        offsetAlong += input.shape[along];
    });
    if (offsetAlong > 0) {
        body.push("}");
    }
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), body, "results": [{ "value": "result", "dtype": node.output.dtype }] });
}
