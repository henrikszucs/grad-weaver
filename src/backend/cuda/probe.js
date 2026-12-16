// The probe of a "cuda" device (../gpu/probe.js): its kernel in PTX written by hand, run as kernels
// run (the buffers' addresses as parameters, a launch, a read). So it checks what the kernels rely
// on: float32 arithmetic, whole numbers up to 2^24, the elements past 2048, and NaN, the
// infinities and -0. PTX's .rn arithmetic is IEEE's, and without .ftz keeps subnormal numbers.
// ISA 7.0 and sm_52, which every driver and GPU the backend takes compiles.

import { CHECKS, COUNT, probeOrRefuse, SEGMENT } from "../gpu/probe.js";

// Threads a block of the probe's launch.
const BLOCK = 256;

// Each check's result, from a and b in %fa and %fb and the index in %fi (as a float).
const RESULTS = {
    "mul": "mul.rn.f32 %fr, %fa, %fb;",
    "add": "add.rn.f32 %fr, %fa, %fb;",
    "div": "div.rn.f32 %fr, %fa, %fb;",
    "sub": "sub.rn.f32 %fr, %fa, %fb;",
    "index": "add.rn.f32 %fr, %fa, %fi;"
};

/** The probe's kernel, `probe`: r[i] = the check of i's segment of a[i] and b[i]. */
export const PROBE_PTX = [
    ".version 7.0",
    ".target sm_52",
    ".address_size 64",
    "",
    ".visible .entry probe(.param .u64 a, .param .u64 b, .param .u64 r)",
    "{",
    "    .reg .pred %p;",
    "    .reg .b32 %i, %segment, %block, %threads, %thread;",
    "    .reg .f32 %fa, %fb, %fi, %fr;",
    "    .reg .b64 %pa, %pb, %pr, %offset;",
    "    ld.param.u64 %pa, [a];",
    "    ld.param.u64 %pb, [b];",
    "    ld.param.u64 %pr, [r];",
    "    cvta.to.global.u64 %pa, %pa;",
    "    cvta.to.global.u64 %pb, %pb;",
    "    cvta.to.global.u64 %pr, %pr;",
    "    mov.u32 %block, %ctaid.x;",
    "    mov.u32 %threads, %ntid.x;",
    "    mov.u32 %thread, %tid.x;",
    "    mad.lo.u32 %i, %block, %threads, %thread;",
    "    mul.wide.u32 %offset, %i, 4;",
    "    add.u64 %pa, %pa, %offset;",
    "    add.u64 %pb, %pb, %offset;",
    "    add.u64 %pr, %pr, %offset;",
    "    ld.global.f32 %fa, [%pa];",
    "    ld.global.f32 %fb, [%pb];",
    "    cvt.rn.f32.u32 %fi, %i;",
    `    div.u32 %segment, %i, ${SEGMENT};`,
    "    mov.f32 %fr, 0f00000000;",
    // The segment's check, each under its own predicate.
    ...CHECKS.flatMap(({ op }, k) => [`    setp.eq.u32 %p, %segment, ${k};`, `    @%p ${RESULTS[op]}`]),
    "    st.global.f32 [%pr], %fr;",
    "    ret;",
    "}",
    ""
].join("\n");

// Compiles the probe's kernel on a device and queues its launch (probeOrRefuse()).
function compute(device, [a, b, results]) {
    const kernel = device.kernel(PROBE_PTX, "probe");
    device.launch(kernel, [COUNT / BLOCK, 1, 1], [BLOCK, 1, 1], [a.address, b.address, results.address]);
}

/**
 * Probes a new device for its resource, and destroys it and throws a DeviceRefusedError where it
 * calculates below what the backend needs. One device of each GPU is probed.
 */
export function requireCapable(device, resource) {
    return probeOrRefuse(device, { "backend": "cuda", resource, "key": `cuda ${device.name}`, "specials": true }, compute);
}
