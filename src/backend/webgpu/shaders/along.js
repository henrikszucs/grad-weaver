// The shaders of takeAlong (elements along an axis picked by indices of the value's own shape) and
// addAlong (values added up into place along it), each the gradient of the other. See
// ops/definitions/along.js. A value is seen as [outer, along, inner] around the axis, as the
// reference kernels see it, with an index for every position.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { perElement, shaderFor, ZERO } from "../wgsl/index.js";
import { rowOf } from "./index-lists.js";

// One invocation per result element, which copies x's element at its index, as stored. A bad
// index gives zeros: the value of the dtype nearest to 0, as on the host.
export function takeAlongShader(node, target) {
    const shader = shaderFor(target);
    const [x, indices] = node.inputs;
    const { dtype } = node.output;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const [, count] = around(indices.shape, node.attrs.axis);
    const total = sizeOf(node.output.shape);
    const main = perElement(total, shader.maxWorkgroups);
    const index = rowOf(shader, indices.dtype, length);
    const zero = shader.store(shader.round(ZERO[shader.computeOf(dtype)], dtype), dtype);
    const lines = [
        ...shader.buffers([x.dtype, indices.dtype], [dtype]),
        "",
        ...main.lines,
        `    let index = ${shader.load("input1[i]", indices.dtype)};`,
        `    if (${index.valid("index")}) {`,
        `        output0[i] = input0[((i / ${count * inner}u) * ${length}u + ${index.row("index")}) * ${inner}u + i % ${inner}u];`,
        "    } else {",
        `        output0[i] = ${zero};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": total };
}

// One invocation per result element, which looks at the indices of its column (its position
// along the axis aside) in order and adds the values of those that name its position: the sums of
// the reference in its order. Exact for integers; its work grows with the result's elements times
// the positions along the axis.
export function addAlongShader(node, target) {
    const shader = shaderFor(target);
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [, count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const total = sizeOf(node.output.shape);
    const main = perElement(total, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const index = rowOf(shader, indices.dtype, size);
    const lines = [
        ...shader.buffers([values.dtype, indices.dtype], [dtype]),
        "",
        ...main.lines,
        `    let position = (i / ${inner}u) % ${size}u;`,
        `    let first = (i / ${size * inner}u) * ${count * inner}u + i % ${inner}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var p = 0u; p < ${count}u; p++) {`,
        `        let at = first + p * ${inner}u;`,
        `        if (${index.named(shader.load("input1[at]", indices.dtype), "position")}) {`,
        `            let v = ${shader.load("input0[at]", values.dtype)};`,
        `            sum += ${shader.widen("v", values.dtype, type)};`,
        "        }",
        "    }",
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": total };
}
