// The kernels of the "vulkan" backend, registered when this module loads (register.js): the
// generator of fused element-wise groups, a kernel of each element-wise op, and the kernels of the
// other ops that the "webgpu" backend registers (../../webgpu/kernels/list.js), whose shaders are
// built with this backend's Shader (shader.js, through the target: device/target.js). All are
// WGSL, compiled to SPIR-V by the backend's compiler (../wgsl/).

import { registerShaderKernels } from "./register.js";

registerShaderKernels("vulkan");
