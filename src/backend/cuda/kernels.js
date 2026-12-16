// The kernels of the "cuda" backend, registered when this module loads: the "vulkan" backend's
// (../vulkan/kernels/register.js), whose SPIR-V the device writes as PTX (ptx/) and the driver
// compiles: the generator of fused element-wise groups, a kernel of each element-wise op, and the
// kernels of the other ops (docs/plans/2026-12-15-cuda-backend.md, decision 11).

import { registerShaderKernels } from "../vulkan/kernels/register.js";

registerShaderKernels("cuda");
