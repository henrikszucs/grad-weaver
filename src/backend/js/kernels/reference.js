// The general "js" kernels: every reference kernel (ops/reference/) is the kernel of its op that
// accepts every shape and dtype (declared as dtypes.js says), named js.<op>.reference. Ops that pass their input through
// need none: their result shares the input's memory. An op defined later with a reference kernel
// of its own (gw.ops.define(), ops/define.js) gets its "js" kernel the same way.

import { getReferenceKernel, hasReferenceKernel } from "../../../ops/reference/index.js";
import { getOp, listOps } from "../../../ops/registry.js";
import { registerKernel } from "../../kernels.js";
import { generalDTypes } from "./dtypes.js";

/** Registers the reference kernel of op `name` as its general "js" kernel. */
export function registerReferenceKernel(name) {
    const reference = getReferenceKernel(name);
    registerKernel({
        "op": name,
        "backend": "js",
        "name": `js.${name}.reference`,
        "dtypes": generalDTypes,
        "create": (node) => ({ "run": (inputs, output) => reference(inputs, node.attrs, output) })
    });
}

for (const op of listOps()) {
    if (hasReferenceKernel(op.name) && !getOp(op.name).passthrough) {
        registerReferenceKernel(op.name);
    }
}
