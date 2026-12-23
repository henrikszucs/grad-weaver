// What the kernels of a WebGPU device are made for (its `target`, as "vulkan"'s device/target.js
// has it): whether it calculates in f16, the grids of workgroups and how many keep it busy, the
// largest block of a product's results an invocation takes, and what attention by tiles needs
// (shaders/attention-tiles.js): subgroups that shuffle, their least size, and the workgroup memory
// a kernel may take.

// Products are spread over at least this many workgroups where their sizes allow (shaders/
// tiled.js), enough to keep a large GPU busy: WebGPU does not tell how many a GPU runs at once.
const PARALLEL_WORKGROUPS = 256;

// But blocks of 4 x 4 are kept down to this many (shaders/blocks.js): a smaller block holds no
// vec4s, and took three times as long.
const SMALL_BLOCK_WORKGROUPS = 64;

// Workgroup memory that tiles of 128 for blocks of 8 x 8 take (shaders/tiled.js: two tiles of
// 16 x 33 vec4s of f32): a device with as much (the adapter's, which the backend asks for) takes
// those blocks, as "vulkan" does; one with less (WebGPU's default 16 KB) those of 4 x 4.
const LARGE_TILES_BYTES = 2 * 16 * 33 * 16;

// Adapters that run on the CPU, by what their info says, as WebGL tells its renderers
// (../../webgl/context.js): SwiftShader, Mesa's lavapipe and llvmpipe, Microsoft's WARP.
const SOFTWARE = /SwiftShader|llvmpipe|softpipe|lavapipe|Basic Render|Software/i;

/** Whether an adapter's info (GPUAdapterInfo, or none) says that it runs on the CPU. */
export function isSoftware(info) {
    return info?.isFallbackAdapter === true || SOFTWARE.test([info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(" "));
}

/**
 * The target of a device of `gpu`, a GPUDevice opened with `features` (a Set), whose subgroups
 * have at least `subgroupSize` invocations, on an adapter that runs on the CPU or not
 * (`software`): { f16, maxWorkgroups, parallelWorkgroups, smallBlockWorkgroups, largestBlock,
 * largestSplitBlock, shuffles, subgroupSize, sharedPerBlock }.
 */
export function targetOf(gpu, features, subgroupSize, software = false) {
    return Object.freeze({
        "f16": features.has("shader-f16") && typeof Float16Array === "function",
        "maxWorkgroups": gpu.limits.maxComputeWorkgroupsPerDimension,
        "parallelWorkgroups": PARALLEL_WORKGROUPS,
        "smallBlockWorkgroups": SMALL_BLOCK_WORKGROUPS,
        // The largest block of a product's results an invocation takes (shaders/blocks.js). On an
        // adapter of the CPU, 4: SwiftShader did not compile a shader of blocks of 8 rows in five
        // minutes, and its page crashed, where blocks of 4 x 4 compiled in 0.6 s (2026-12-23).
        "largestBlock": !software && gpu.limits.maxComputeWorkgroupStorageSize >= LARGE_TILES_BYTES ? 8 : 4,
        // A split product's passes keep blocks of 4 x 4 (shaders/products.js): in 8 x 4, as "vulkan"'s
        // take them, DeiT-tiny's weights' gradients (sums of 25,216 terms into 192 x 768) took 50% longer.
        "largestSplitBlock": 4,
        "shuffles": features.has("subgroups"),
        "subgroupSize": features.has("subgroups") ? subgroupSize ?? 0 : 0,
        "sharedPerBlock": gpu.limits.maxComputeWorkgroupStorageSize
    });
}
