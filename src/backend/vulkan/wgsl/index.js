// The compiler of the WGSL that the GPU backends write into SPIR-V, for the "vulkan" backend:
// so the kernels of "webgpu" (their shaders' text, wgsl/ and shaders/ there) and the backend's
// own run as they are, with what Vulkan adds: the widths f64, i64, u64, i8, u8, i16 and u16.
// lexer.js and parser.js read the source; program.js compiles its declarations, statements.js and
// evaluate.js its statements and expressions, into the SPIR-V builder (../spirv/).
//
// Not WGSL's bindings: a storage buffer `@binding(n)` is reached by the address that the kernel's
// push constants hold at byte 8n, so a kernel binds as many buffers as the push constants hold
// (the device's maxBindings) and a buffer may pass 4 GiB. A device's float controls are asked
// for where it has them: NaN, the infinities and -0 kept, and subnormal numbers kept. A module of
// subgroup matrices is in Vulkan's memory model, which SPV_KHR_cooperative_matrix asks for there;
// any other in GLSL450's.

import { Capability, ExecutionMode, ExecutionModel, MemoryModel } from "../spirv/enums.js";
import { SpirvModule } from "../spirv/module.js";
import { valueOf } from "./builder.js";
import { evaluate } from "./evaluate.js";
import { WgslError } from "./lexer.js";
import { parse } from "./parser.js";
import { Program } from "./program.js";

export { WgslError };

// The capabilities that each scalar type needs.
const CAPABILITIES = {
    "f64": [Capability.Float64], "f16": [Capability.Float16, Capability.StorageBuffer16BitAccess],
    "i16": [Capability.Int16, Capability.StorageBuffer16BitAccess], "u16": [Capability.Int16, Capability.StorageBuffer16BitAccess],
    "i8": [Capability.Int8, Capability.StorageBuffer8BitAccess], "u8": [Capability.Int8, Capability.StorageBuffer8BitAccess],
    "bf16": [Capability.BFloat16TypeKHR], "matrix": [Capability.CooperativeMatrixKHR],
    "bf16-matrix": [Capability.CooperativeMatrixKHR, Capability.BFloat16CooperativeMatrixKHR],
    "shuffle": [Capability.GroupNonUniform, Capability.GroupNonUniformShuffle],
    "matrix-elements": [Capability.CooperativeMatrixKHR, Capability.CooperativeMatrixReductionsNV, Capability.CooperativeMatrixConversionsNV, Capability.CooperativeMatrixPerElementOperationsNV]
};

// The extensions of SPIR-V that each needs.
const EXTENSIONS = {
    "bf16": ["SPV_KHR_bfloat16"], "matrix": ["SPV_KHR_cooperative_matrix"], "bf16-matrix": ["SPV_KHR_cooperative_matrix", "SPV_KHR_bfloat16"],
    "matrix-elements": ["SPV_KHR_cooperative_matrix", "SPV_NV_cooperative_matrix2"]
};

// The optional feature of a device (its target) that each scalar type needs.
const FEATURES = {
    "f64": "float64", "f16": "float16", "i16": "int16", "u16": "int16", "i8": "int8", "u8": "int8",
    "bf16": "bfloat16", "matrix": "cooperativeMatrix", "bf16-matrix": "bfloat16Matrix", "matrix-elements": "matrixElements"
};
const USES = { "matrix": "multiplies subgroup matrices", "bf16-matrix": "multiplies subgroup matrices of bf16", "matrix-elements": "works on each element of a subgroup matrix" };

// What a module of subgroup matrices uses: it is compiled in Vulkan's memory model.
const MATRICES = Object.keys(USES);

// The float controls, by the target's properties: [its name there, capability, execution mode].
// Not RoundingModeRTE, which GPUs round by anyway, and which made NVIDIA's driver (621.01) take a
// slow path: a loop with a division and a square root took 8 times as long.
const FLOAT_CONTROLS = [
    ["signedZeroInfNanPreserve", Capability.SignedZeroInfNanPreserve, ExecutionMode.SignedZeroInfNanPreserve],
    ["denormPreserve", Capability.DenormPreserve, ExecutionMode.DenormPreserve]
];

/**
 * Compiles a compute shader's source for a device's `target` ({ float64, float16, int16, int8,
 * signedZeroInfNanPreserve, denormPreserve }: the last two by width).
 * Returns { words, pushBytes, workgroupSize }: the SPIR-V, the bytes of addresses its push
 * constants take, and its workgroup's size. Throws a WgslError where the source is not one it
 * compiles, or needs what the device lacks. A module of subgroup matrices is compiled twice: once
 * to tell (by the types it makes), then in Vulkan's memory model (the target's `vulkanMemory`:
 * builder.js memoryOperands() and barrierSemantics()).
 */
export function compileWgsl(source, target) {
    const { compiled, matrices } = compileModule(source, target);
    return matrices && target.vulkanMemory !== true ? compileModule(source, { ...target, "vulkanMemory": true }).compiled : compiled;
}

// The module of a source for a target: { compiled, matrices } (whether it has subgroup matrices).
function compileModule(source, target) {
    const declarations = parse(source);
    const entry = declarations.find((declaration) => declaration.kind === "fn" && declaration.attributes.compute !== undefined);
    if (entry === undefined) {
        throw new WgslError("The source has no @compute function.");
    }
    const m = new SpirvModule();
    const program = new Program(m, target, declarations);
    const main = program.compileFunctions(entry);
    const context = { "module": program, "scopes": [], "targets": [] };
    const workgroupSize = (entry.attributes.workgroup_size ?? []).map((expression) => Number(valueOf(context, evaluate(context, expression)).constant));
    while (workgroupSize.length < 3) {
        workgroupSize.push(1);
    }
    m.capability(Capability.Shader, Capability.Int64, Capability.PhysicalStorageBufferAddresses);
    if (target.vulkanMemory === true) {
        m.capability(Capability.VulkanMemoryModel, Capability.VulkanMemoryModelDeviceScope);
    }
    for (const name of program.used) {
        if (Object.hasOwn(FEATURES, name) && !target[FEATURES[name]]) {
            throw new WgslError(`The kernel ${USES[name] ?? `calculates in ${name}`}, which this device was not opened with (its feature "${FEATURES[name]}").`);
        }
        m.capability(...(CAPABILITIES[name] ?? []));
        (EXTENSIONS[name] ?? []).forEach((extension) => m.extension(extension));
    }
    m.entryPoint(ExecutionModel.GLCompute, main, "main", program.interfaces);
    m.executionMode(main, ExecutionMode.LocalSize, ...workgroupSize);
    const widths = [16, 32, 64].filter((width) => width === 32 || program.used.has(`f${width}`));
    for (const [property, capability, mode] of FLOAT_CONTROLS) {
        for (const width of widths.filter((each) => target[property]?.[each])) {
            m.capability(capability);
            m.executionMode(main, mode, width);
        }
    }
    const words = m.words(target.vulkanMemory === true ? MemoryModel.Vulkan : MemoryModel.GLSL450);
    return { "compiled": { words, "pushBytes": program.pushBytes, workgroupSize }, "matrices": MATRICES.some((name) => program.used.has(name)) };
}
