// The timing of a "webgpu" device's dispatches on the GPU, for the tools that compare it
// (tests/bench/zoo/zoo-beside.mjs): a GPUDevice made as the backend makes its own
// (src/backend/webgpu/index.js: its optional features and limits) with "timestamp-query" too, and
// a timing that the device's commands give each dispatch a pass of its own with (its `timing`:
// src/backend/webgpu/device/commands.js), two timestamps a dispatch in a query set, resolved into a
// buffer at each submit and copied to a staging buffer, read once the calls are done. As
// tests/bench/kernels/webgpu-profile.mjs times them, which stays as it is.

// WebGPU's flags, from its specification (Node has no globals of them).
const USAGE = { "MAP_READ": 0x1, "COPY_SRC": 0x4, "COPY_DST": 0x8, "QUERY_RESOLVE": 0x200 };

// The dispatches a query set times: WebGPU allows 4,096 queries a set, two a dispatch.
const PER_SET = 2048;

// What the backend asks of an adapter for a device of its own (src/backend/webgpu/index.js): keep
// these in step with it, so that the device timed is the backend's.
const FEATURES = ["shader-f16", "subgroups"];
const LIMITS = ["maxBufferSize", "maxStorageBufferBindingSize", "maxStorageBuffersPerShaderStage", "maxComputeWorkgroupStorageSize"];

/** A GPUDevice of `gpu`'s high-performance adapter as the backend makes one, with "timestamp-query". */
export async function timedDevice(gpu) {
    const adapter = await gpu.requestAdapter({ "powerPreference": "high-performance" });
    if (!adapter.features.has("timestamp-query")) {
        throw new Error("This GPU's WebGPU has no \"timestamp-query\".");
    }
    return adapter.requestDevice({
        "requiredFeatures": ["timestamp-query", ...FEATURES.filter((feature) => adapter.features.has(feature))],
        "requiredLimits": Object.fromEntries(LIMITS.map((limit) => [limit, adapter.limits[limit]]))
    });
}

// The timing of a device's dispatches (the device's `timing`): writes(), the timestampWrites of a
// dispatch's pass; resolve(encoder), before the encoder is finished; dispatches(), what was sent. A
// query set holds 2,048 dispatches (WebGPU's 4,096 queries); a submit of more takes more of them.
export class WebGpuTiming {
    label = "(no label)";
    #gpu;
    // The query sets and the buffers they are resolved into, [{ querySet, resolved }], kept for
    // later submits; the labels of the dispatches recorded since the last submit; the submits'
    // staging buffers.
    #sets = [];
    #labels = [];
    #sent = [];

    constructor(gpu) {
        this.#gpu = gpu;
    }

    writes() {
        const at = this.#labels.length;
        const set = Math.floor(at / PER_SET);
        if (set === this.#sets.length) {
            this.#sets.push({
                "querySet": this.#gpu.createQuerySet({ "type": "timestamp", "count": 2 * PER_SET }),
                "resolved": this.#gpu.createBuffer({ "size": 16 * PER_SET, "usage": USAGE.QUERY_RESOLVE | USAGE.COPY_SRC })
            });
        }
        this.#labels.push(this.label);
        const index = at % PER_SET;
        return { "querySet": this.#sets[set].querySet, "beginningOfPassWriteIndex": 2 * index, "endOfPassWriteIndex": 2 * index + 1 };
    }

    resolve(encoder) {
        const count = this.#labels.length;
        if (count === 0) {
            return;
        }
        const staging = this.#gpu.createBuffer({ "size": 16 * count, "usage": USAGE.MAP_READ | USAGE.COPY_DST });
        for (let set = 0; set * PER_SET < count; set++) {
            const many = Math.min(PER_SET, count - set * PER_SET);
            const { querySet, resolved } = this.#sets[set];
            encoder.resolveQuerySet(querySet, 0, 2 * many, resolved, 0);
            encoder.copyBufferToBuffer(resolved, 0, staging, 16 * set * PER_SET, 16 * many);
        }
        this.#sent.push({ "labels": this.#labels, staging });
        this.#labels = [];
    }

    // The dispatches sent since the last call: [{ label, ms }].
    async dispatches() {
        const sent = this.#sent;
        this.#sent = [];
        const result = [];
        for (const { labels, staging } of sent) {
            await staging.mapAsync(USAGE.MAP_READ);
            const stamps = new BigInt64Array(staging.getMappedRange());
            labels.forEach((label, k) => result.push({ label, "ms": Number(stamps[2 * k + 1] - stamps[2 * k]) / 1e6 }));
            staging.unmap();
            staging.destroy();
        }
        return result;
    }

    destroy() {
        this.#sets.forEach(({ querySet, resolved }) => {
            querySet.destroy();
            resolved.destroy();
        });
    }
}
