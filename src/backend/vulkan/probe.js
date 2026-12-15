// The probe of a Vulkan device (../gpu/probe.js): its shader in SPIR-V, written with the builder
// (spirv/), run as kernels run: the buffers' addresses in its push constants, a dispatch, a read.
// So it checks what the kernels rely on: float32 arithmetic, whole numbers up to 2^24, the
// elements past 2048, and NaN, the infinities and -0, which a driver may assume away unless the
// shader asks to keep them (SignedZeroInfNanPreserve, where the device has it).

import { CHECKS, COUNT, probeOrRefuse, SEGMENT } from "../gpu/probe.js";
import { BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, MemoryAccess, Op, StorageClass } from "./spirv/enums.js";
import { SpirvModule } from "./spirv/module.js";

const WORKGROUP = 64;

/**
 * The probe's shader: each invocation `i` calculates its segment's check (CHECKS) from inputs a
 * and b, whose addresses, and that of the results, are its push constants (three 64-bit words).
 * `preserve`: the device keeps NaN, the infinities and -0 of float32 when asked.
 */
export function probeShader(preserve) {
    const m = new SpirvModule();
    m.capability(Capability.Shader, Capability.Int64, Capability.PhysicalStorageBufferAddresses);
    const voidType = m.voidType();
    const uint = m.intType(32, false);
    const u64 = m.intType(64, false);
    const float = m.floatType(32);
    const bool = m.boolType();
    const ids = m.variable(m.pointerType(StorageClass.Input, m.vectorType(uint, 3)), StorageClass.Input);
    m.decorate(ids, Decoration.BuiltIn, BuiltIn.GlobalInvocationId);
    const constantsType = m.structType([u64, u64, u64], { "offsets": [0, 8, 16], "block": true });
    const constants = m.variable(m.pointerType(StorageClass.PushConstant, constantsType), StorageClass.PushConstant);
    const addressPointer = m.pointerType(StorageClass.PushConstant, u64);
    const element = m.pointerType(StorageClass.PhysicalStorageBuffer, float, 4);
    const main = m.id();
    m.entryPoint(ExecutionModel.GLCompute, main, "main", [ids, constants]);
    m.executionMode(main, ExecutionMode.LocalSize, WORKGROUP, 1, 1);
    if (preserve) {
        m.capability(Capability.SignedZeroInfNanPreserve);
        m.executionMode(main, ExecutionMode.SignedZeroInfNanPreserve, 32);
    }
    // The body: constants are declared as it is written, before words() orders the sections.
    m.emit(Op.Function, voidType, main, FunctionControl.None, m.functionType(voidType));
    m.label();
    const i = m.result(Op.CompositeExtract, uint, m.result(Op.Load, m.vectorType(uint, 3), ids), 0);
    const pointerTo = (member) => {
        const address = m.result(Op.Load, u64, m.result(Op.AccessChain, addressPointer, constants, m.constant(uint, member)));
        return m.result(Op.PtrAccessChain, element, m.result(Op.ConvertUToPtr, element, address), i);
    };
    const a = m.result(Op.Load, float, pointerTo(0), MemoryAccess.Aligned, 4);
    const b = m.result(Op.Load, float, pointerTo(1), MemoryAccess.Aligned, 4);
    const results = {
        "mul": m.result(Op.FMul, float, a, b),
        "add": m.result(Op.FAdd, float, a, b),
        "div": m.result(Op.FDiv, float, a, b),
        "sub": m.result(Op.FSub, float, a, b),
        "index": m.result(Op.FAdd, float, a, m.result(Op.ConvertUToF, float, i))
    };
    // The result of the segment's check: a choice among them, from the last segment to the first.
    const segment = m.result(Op.UDiv, uint, i, m.constant(uint, SEGMENT));
    let r = m.constant(float, 0);
    for (let k = CHECKS.length - 1; k >= 0; k--) {
        r = m.result(Op.Select, float, m.result(Op.IEqual, bool, segment, m.constant(uint, k)), results[CHECKS[k].op], r);
    }
    m.emit(Op.Store, pointerTo(2), r, MemoryAccess.Aligned, 4);
    m.emit(Op.Return);
    m.emit(Op.FunctionEnd);
    return m.words();
}

// Compiles the probe's shader on a device and queues its dispatch (probeOrRefuse()).
function compute(device, [a, b, results]) {
    const pipeline = device.pipeline(probeShader(device.target.signedZeroInfNanPreserve[32]));
    // In an ArrayBuffer of its own: a small typed array of its own may live in the JavaScript heap.
    const constants = new BigUint64Array(new ArrayBuffer(24));
    constants.set([a.address, b.address, results.address]);
    device.dispatch(pipeline, new Uint8Array(constants.buffer), [COUNT / WORKGROUP, 1, 1]);
}

/**
 * Probes a new device for its resource, and destroys it and throws a DeviceRefusedError where it
 * calculates below what the backend needs. One device of each GPU is probed.
 */
export function requireCapable(device, resource) {
    return probeOrRefuse(device, { "backend": "vulkan", resource, "key": `vulkan ${device.name}`, "specials": true }, compute);
}
