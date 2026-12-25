// Max pooling in float32 (maxPool, and maxPoolGrad, its gradient) along one, two or three spatial
// axes, where the ops' decompositions are copies of x's windows (pool-windows.js), a reduction,
// and for the gradient those copies' gradients: many dispatches over a value several times x's
// size. The windows go where the decomposition puts them (windowAxes()), a padded position
// holding -Infinity, which is never above anything, so the kernels skip it. Fewer spatial axes are
// more of size 1, so that one shader of three serves all.
// - maxPool: an invocation per result, the largest of its window as Math.max finds it (NaN wins,
//   +0 over -0), the decomposition's reduceMax exactly;
// - maxPoolGrad: an invocation per window counts its elements that y is not above (ties and NaN
//   count, a padded one too where y is -Infinity or NaN), as reduceMaxGrad does, and keeps the
//   window's share of its gradient in scratch memory; then an invocation per element of x adds the
//   shares of the windows it is in where y is not above it, at most ceil(window / stride) an axis.

import { windowAxes } from "../../../ops/definitions/composite/pool-windows.js";
import { perElement, shaderFor } from "../wgsl/index.js";
import { perItem } from "./groups.js";

// -Infinity, made at run time from a u32 the shader has (`name`): WGSL refuses an infinite
// constant (as reduce.js's smallestOf()).
const negativeInfinity = (name) => `bitcast<f32>(0xff800000u | (${name} & 0u))`;
const AXES = 3;

// Where the windows of a pooling of x [batch, ...sizes, channels] go, as three spatial axes.
function geometryOf(node) {
    const x = node.inputs[0].shape;
    const { window, strides, padding, pads = null, ceilMode = false } = node.attrs;
    const steps = strides ?? window;
    const axes = windowAxes(x, window, steps, padding, pads, ceilMode);
    const ahead = (values, fill) => [...new Array(AXES - values.length).fill(fill), ...values];
    return {
        "batch": x[0],
        "channels": x.at(-1),
        "sizes": ahead(x.slice(1, -1), 1),
        "window": ahead(window, 1),
        "strides": ahead(steps, 1),
        "out": ahead(axes.map(({ out }) => out), 1),
        "before": ahead(axes.map(({ before }) => before), 0)
    };
}

// The number of positions of [batch, ...sizes, channels].
const countOf = (batch, sizes, channels) => batch * sizes.reduce((a, b) => a * b, 1) * channels;

// WGSL that finds from `name` (u32) the channel c, the sample n and the position along each axis
// (`prefix` 0 to 2, i32) of an element of [batch, ...sizes, channels].
function positionOf(name, prefix, sizes, channels) {
    const lines = [`let c = ${name} % ${channels}u;`];
    let step = channels;
    for (let axis = AXES - 1; axis >= 0; axis--) {
        lines.push(`let ${prefix}${axis} = i32((${name} / ${step}u) % ${sizes[axis]}u);`);
        step *= sizes[axis];
    }
    lines.push(`let n = ${name} / ${step}u;`);
    return lines;
}

// The offset of [n, p0, p1, p2, c] in [batch, ...sizes, channels] (WGSL, the positions i32).
const offsetOf = (sizes, channels, [p0, p1, p2]) => `((n * ${sizes[0]}u + u32(${p0})) * ${sizes[1]}u + u32(${p1})) * ${sizes[2]}u * ${channels}u + u32(${p2}) * ${channels}u + c`;

// WGSL lines that walk the positions of window o (its start s0 to s2 found from o0 to o2):
// `inside` runs for a position of x (r0 to r2), `outside` for a padded one.
function walk(geometry, inside, outside = []) {
    const { window, strides, before, sizes } = geometry;
    const starts = [0, 1, 2].map((axis) => `let s${axis} = o${axis} * ${strides[axis]}i - ${before[axis]}i;`);
    const within = [0, 1, 2].map((axis) => `r${axis} >= 0i && r${axis} < ${sizes[axis]}i`).join(" && ");
    return [
        ...starts,
        `for (var k0 = 0i; k0 < ${window[0]}i; k0++) {`,
        `    for (var k1 = 0i; k1 < ${window[1]}i; k1++) {`,
        `        for (var k2 = 0i; k2 < ${window[2]}i; k2++) {`,
        "            let r0 = s0 + k0;",
        "            let r1 = s1 + k1;",
        "            let r2 = s2 + k2;",
        `            if (${within}) {`,
        ...inside.map((line) => `                ${line}`),
        ...(outside.length > 0 ? ["            } else {", ...outside.map((line) => `                ${line}`)] : []),
        "            }",
        "        }",
        "    }",
        "}"
    ];
}

/** maxPool in float32: an invocation per result. */
export function maxPoolShader(node, target) {
    const shader = shaderFor(target);
    const geometry = geometryOf(node);
    const { batch, sizes, out, channels } = geometry;
    const results = countOf(batch, out, channels);
    const main = perElement(results, shader.maxWorkgroups, "o");
    const lines = [
        ...shader.buffers(["float32"], ["float32"]),
        "",
        ...main.lines,
        ...[
            ...positionOf("o", "o", out, channels),
            `var largest = ${negativeInfinity("o")};`,
            ...walk(geometry, [`largest = ${shader.max("largest", `input0[${offsetOf(sizes, channels, ["r0", "r1", "r2"])}]`, "f32")};`]),
            "output0[o] = largest;"
        ].map((line) => `    ${line}`),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, "count": results };
}

/**
 * maxPoolGrad in float32 (x, y, g): the windows' shares, then x's gradient. Where no two windows
 * hold an element (each stride at least its window: mnist-cnn's 2 x 2 of stride 2), in one pass
 * without scratch memory, each element working out the share of the window it is in: the shares'
 * pass and its memory took a convolutional benchmark's step 0.83 ms to 0.88 on "cuda".
 */
export function maxPoolGradPasses(node, target) {
    const geometry = geometryOf(node);
    const { batch, sizes, channels, window, strides, out, before } = geometry;
    const windows = countOf(batch, out, channels);
    // Window o's share of its gradient (o0 to o2 its position, n and c its sample and channel).
    const share = [
        "let largest = input1[o];",
        "var ties = 0.0;",
        ...walk(geometry, [`ties += select(1.0, 0.0, largest > input0[${offsetOf(sizes, channels, ["r0", "r1", "r2"])}]);`], [`ties += select(1.0, 0.0, largest > ${negativeInfinity("o")});`]),
        "let share = input2[o] / ties;"
    ];
    const apart = [0, 1, 2].every((axis) => strides[axis] >= window[axis]);
    const shares = perItem(3, windows, ["let o = item;", ...positionOf("o", "o", out, channels), ...share, "scratch[o] = share;"], target.maxWorkgroups);
    // The windows that hold position p of an axis: those that start within window - 1 before it.
    const span = (axis) => [
        `let first${axis} = max(p${axis} + ${before[axis] - window[axis] + 1 + strides[axis] - 1}i, 0i) / ${strides[axis]}i;`,
        `let last${axis} = min((p${axis} + ${before[axis]}i) / ${strides[axis]}i, ${out[axis] - 1}i);`
    ];
    const window_ = `((n * ${out[0]}u + u32(w0)) * ${out[1]}u + u32(w1)) * ${out[2]}u * ${channels}u + u32(w2) * ${channels}u + c`;
    // The share of window o, kept by the first pass or, windows apart, worked out here.
    const added = apart ? ["let o0 = w0;", "let o1 = w1;", "let o2 = w2;", ...share, "sum += share;"] : ["sum += scratch[o];"];
    const body = [
        "let e = item;",
        ...positionOf("e", "p", sizes, channels),
        "let value = input0[e];",
        ...span(0),
        ...span(1),
        ...span(2),
        "var sum = 0.0;",
        "for (var w0 = first0; w0 <= last0; w0++) {",
        "    for (var w1 = first1; w1 <= last1; w1++) {",
        "        for (var w2 = first2; w2 <= last2; w2++) {",
        `            let o = ${window_};`,
        "            if (!(input1[o] > value)) {",
        ...added.map((line) => `                ${line}`),
        "            }",
        "        }",
        "    }",
        "}",
        "output0[e] = sum;"
    ];
    if (apart) {
        const shader = shaderFor(target);
        const main = perElement(countOf(batch, sizes, channels), shader.maxWorkgroups, "item");
        const lines = [...shader.buffers(["float32", "float32", "float32"], ["float32"]), "", ...main.lines, ...body.map((line) => `    ${line}`), "}"];
        return { "passes": [{ "source": shader.source(lines), "workgroups": main.workgroups, "count": countOf(batch, sizes, channels) }], "scratch": 0 };
    }
    return { "passes": [shares, perItem(3, countOf(batch, sizes, channels), body, target.maxWorkgroups)], "scratch": 4 * windows };
}
