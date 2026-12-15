// Vulkan cases: the conformance sweep (../conformance/gpu.js) of every element-wise op on the
// "vulkan" backend, for every dtype it takes, compared with the interpreter as agreement.js
// says; on the device as it is opened (float64, float16 and the 8- and 16-bit integers in their
// own widths) and on one opened without those features (widened as on WebGPU, float64 on the
// host). The other ops' kernels come with the plan's step 3 (docs/plans/2026-12-15-vulkan-backend.md),
// and with them the whole sweep. Run in Node by tests/vulkan/vulkan-conformance.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { listOps } from "../../../src/ops/registry.js";
import { conformanceCases } from "../conformance/gpu.js";
import { caseList } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const ELEMENTWISE = new Set(listOps().filter((op) => op.elementwise).map((op) => op.name));

for (const [label, options] of [["", {}], [", on a device opened without its optional features", { "features": [] }]]) {
    for (const { name, run } of conformanceCases((device) => ({ device, "backend": "vulkan" }))) {
        const op = name.slice("conformance: ".length).split(",")[0];
        if (ELEMENTWISE.has(op)) {
            add(`${name}${label}`, () => onResource({ "backend": "vulkan", options }, (resource) => run(getResource(resource).device)));
        }
    }
}
