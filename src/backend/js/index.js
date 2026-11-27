// The "js" backend: runs on the CPU in plain JavaScript. It is the default backend, and its
// reference kernels are what every other backend is tested against.
// See "Backend interface" in docs/plans/core-architecture.md.

import { trackBytes, untrackBytes } from "../../core/memory.js";
import { getOp, listOps } from "../../ops/registry.js";
import { getReferenceKernel, hasReferenceKernel } from "../../ops/reference/index.js";
import { registerKernel } from "../kernels.js";

// A "js" device is this process's memory. Buffers are ArrayBuffers.
class JsDevice {
    features = new Set();
    #resource;
    #buffers = new Set();

    constructor(resource) {
        this.#resource = resource;
    }

    allocate(byteLength) {
        const buffer = new ArrayBuffer(byteLength);
        this.#buffers.add(buffer);
        trackBytes(this.#resource, byteLength);
        return buffer;
    }

    free(buffer) {
        if (this.#buffers.delete(buffer)) {
            untrackBytes(this.#resource, buffer.byteLength);
        }
    }

    // Kernels run at once on this backend, so there is nothing to send.
    async submit() {}

    destroy() {
        for (const buffer of [...this.#buffers]) {
            this.free(buffer);
        }
    }
}

export default {
    "name": "js",
    "interfaceVersion": 1,
    async isAvailable() {
        return true;
    },
    async createDevice({ resource }) {
        return new JsDevice(resource);
    }
};

// --- Kernels ----------------------------------------------------------------------------------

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

/**
 * Matrix product, one result row at a time. For each row of `a`, the rows of `b` are scaled and
 * added up into a row of doubles, which is then stored. Memory is walked in order, which makes
 * this several times faster than the reference kernel. The additions happen in the same order
 * and precision as in the reference, so the result is bit-for-bit the same.
 */
registerKernel({
    "op": "matmul",
    "backend": "js",
    "name": "js.matmul.rows",
    "cost": () => 0.25,
    "create": () => {
        let sums = new Float64Array(0);
        return {
            "run": ([a, b], output) => {
                const [rows, inner] = a.shape;
                const columns = b.shape[1];
                if (sums.length !== columns) {
                    sums = new Float64Array(columns);
                }
                const left = a.data;
                const right = b.data;
                const result = output.data;
                for (let i = 0; i < rows; i++) {
                    sums.fill(0);
                    for (let k = 0; k < inner; k++) {
                        const scale = left[i * inner + k];
                        const offset = k * columns;
                        for (let j = 0; j < columns; j++) {
                            sums[j] += scale * right[offset + j];
                        }
                    }
                    result.set(sums, i * columns);
                }
                return result;
            }
        };
    }
});
