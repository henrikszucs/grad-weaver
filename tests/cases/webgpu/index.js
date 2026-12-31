// The test cases of the "webgpu" backend, written to run in Node (tests/webgpu-*.test.js, with
// the "webgpu" package) and in a browser (tests/browser/browser-webgpu.test.js, with Playwright) alike:
// they import only from src/ and use nothing of Node (nor `using` declarations). Each case is
// { name, run(devices) }, where `devices` is { device, plain }: two devices of the same GPU, the
// first with every optional feature (so float16 and fp8 are stored in 16 bits where the GPU has
// "shader-f16"), the second with none (everything in 32 bits). New cases go into the file of
// their group.

import { cases as applicationDevice } from "./application-device.js";
import { cases as batchSizes } from "./batch-sizes.js";
import { cases as computationModels } from "./computation-models.js";
import { cases as computationTraining } from "./computation-training.js";
import { cases as computations } from "./computations.js";
import { cases as device } from "./device.js";
import { cases as distribution } from "./distribution.js";
import { cases as edgeCases } from "./edge-cases.js";
import { cases as elementwise } from "./elementwise.js";
import { cases as fallback } from "./fallback.js";
import { cases as finishedConvolutions } from "./finished-convolutions.js";
import { cases as finishedProducts } from "./finished-products.js";
import { cases as handedSteps } from "./handed-steps.js";
import { cases as keptWork } from "./kept-work.js";
import { cases as kernels } from "./kernels.js";
import { cases as mathEdgeCases } from "./math-edge-cases.js";
import { cases as nestedModels } from "./nested-models.js";
import { cases as pixels } from "./pixels.js";
import { cases as precision } from "./precision.js";
import { cases as probe } from "./probe.js";
import { cases as products } from "./products.js";
import { cases as statistics } from "./statistics.js";
import { cases as stepEdgeCases } from "./step-edge-cases.js";
import { cases as tensorDatasets } from "./tensor-datasets.js";
import { cases as tensors } from "./tensors.js";
import { cases as training } from "./training.js";

export { openDevices } from "./checks.js";

export const cases = [...elementwise, ...mathEdgeCases, ...kernels, ...products, ...finishedConvolutions, ...finishedProducts, ...statistics, ...device, ...fallback, ...precision, ...training, ...distribution, ...tensors, ...tensorDatasets, ...pixels, ...applicationDevice, ...edgeCases, ...stepEdgeCases, ...handedSteps, ...keptWork, ...computations, ...computationModels, ...computationTraining, ...nestedModels, ...batchSizes, ...probe];
