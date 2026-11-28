// The general "js" kernels: every reference kernel (ops/reference/) is the kernel of its op that
// accepts every shape and dtype, named js.<op>.reference. Ops that pass their input through
// need none: their result shares the input's memory.

import { getReferenceKernel, hasReferenceKernel } from "../../../ops/reference/index.js";
import { getOp, listOps } from "../../../ops/registry.js";
import { registerKernel } from "../../kernels.js";

// Every reference kernel is a general "js" kernel for its op.
for (const op of listOps()) {
    if (hasReferenceKernel(op.name) && !getOp(op.name).passthrough) {
        const reference = getReferenceKernel(op.name);
        registerKernel({
            "op": op.name,
            "backend": "js",
            "name": `js.${op.name}.reference`,
            "create": (node) => ({ "run": (inputs, output) => reference(inputs, node.attrs, output) })
        });
    }
}
