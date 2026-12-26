// The distinct products and convolutions of a network's training step, as large-products-clock.mjs
// times them one at a time: those of large-networks.mjs's networks (GPT-2 small, ResNet-50) or of
// the zoo's (tests/bench/zoo/networks.mjs), each with its operands' stored shapes, the transposes
// the graph reads them through, how many times the step holds it and its multiply-adds.

import { resolveShape, sizeOf } from "../../../src/core/graph/shape.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { INTERNALS } from "../../../src/model/model.js";
import { NETWORKS as LARGE } from "./large-networks.mjs";
import { NETWORKS as ZOO } from "../zoo/networks.mjs";

const COMPUTES = /^(matmul|dense|conv)/;

// An operand of a case: its stored shape, the permutation of a transpose the graph reads it through.
function operandOf(input, batch) {
    const transposed = input.node.op === "transpose";
    const source = transposed ? input.node.inputs[0] : input;
    return { "shape": resolveShape(source.shape, batch), "permutation": transposed ? input.node.attrs.axes ?? null : undefined, "dtype": source.dtype };
}

// The multiply-adds of a product or convolution, as large-products.mjs counts them.
function multiplyAddsOf(op, shapes, output) {
    if (op.startsWith("matmul") || op === "dense") {
        return sizeOf(output) * shapes[0].at(-1);
    }
    if (op.endsWith("KernelGradient")) {
        return sizeOf(shapes[1]) * sizeOf(output) / output.at(-1);
    }
    return sizeOf(op.includes("Transpose") ? shapes[0] : output) * sizeOf(shapes[1]) / shapes[1].at(-1);
}

// The network's cases, [{ op, attrs, version, operands, output, count, multiplyAdds }], and its
// batch; its graph is built on a "js" resource of its own, which nothing runs on.
export async function casesOf(gw, name, precision) {
    const resource = await gw.backend.addResource({ "backend": "js" });
    const compile = precision === null ? undefined : { precision };
    const large = Object.hasOwn(LARGE, name);
    if (!large && !Object.hasOwn(ZOO, name)) {
        throw new Error(`No network "${name}": ${[...Object.keys(LARGE), ...Object.keys(ZOO)].join(", ")}`);
    }
    const { batch } = large ? LARGE[name] : ZOO[name];
    const model = large ? await LARGE[name].create(resource, compile) : await ZOO[name].create(gw, { "resources": [resource], compile });
    try {
        const { built } = model[INTERNALS]();
        const cases = new Map();
        for (const node of [...neededNodes(built.train.fetches, built.train.assigns)].filter((each) => COMPUTES.test(each.op))) {
            const operands = node.inputs.map((input) => operandOf(input, batch));
            const output = resolveShape(node.outputs[0].shape, batch);
            const key = JSON.stringify([node.op, operands, node.attrs]);
            const found = cases.get(key) ?? { "op": node.op, "attrs": node.attrs, "version": node.version, operands, output, "count": 0, "multiplyAdds": multiplyAddsOf(node.op, node.inputs.map((input) => resolveShape(input.shape, batch)), output) };
            found.count++;
            cases.set(key, found);
        }
        return { "cases": [...cases.values()], batch };
    } finally {
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
}

// A case in a line: its op, its operands' shapes (T for one read through a transpose), a kernel
// gradient's kernel size (which its operands do not tell: DDPM's 3 x 3 convolutions and its 1 x 1
// shortcuts have the same), its strides.
export function describe({ op, operands, attrs }) {
    const size = attrs.size ? ` ${attrs.size.join("x")}` : "";
    return `${op} ${operands.map(({ shape, permutation }) => `${permutation === undefined ? "" : "T"}[${shape.join(", ")}]`).join(" ")}${size}${attrs.strides ? ` /${attrs.strides[0]}` : ""}`;
}
