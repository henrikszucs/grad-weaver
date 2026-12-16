// The compute pipelines of a Vulkan device, kept by their SPIR-V: each a shader module's entry
// point "main", in the one pipeline layout every kernel shares, which has no descriptor sets, only
// push constants (buffers are reached by their addresses, which the push constants hold). Vulkan
// compiles a pipeline as it is made, so it is ready at once (compiled() resolves at once).

import { STAGE_COMPUTE } from "../driver/flags.js";
import { cString } from "../driver/layouts.js";
import { check } from "../driver/results.js";

const ENTRY = cString("main");

export class Pipelines {
    #context;
    #layout;
    // The SPIR-V's words, joined -> { pipeline, layout }.
    #pipelines = new Map();

    // `pushBytes`: the push constants each kernel may have, a multiple of 4.
    constructor(context, pushBytes) {
        this.#context = context;
        const { driver: { vk, structure }, device } = context;
        const range = structure("VkPushConstantRange", { "stageFlags": STAGE_COMPUTE, "offset": 0, "size": pushBytes });
        const handle = new BigUint64Array(1);
        check(vk.vkCreatePipelineLayout(device, structure("VkPipelineLayoutCreateInfo", { "pushConstantRangeCount": 1, "pPushConstantRanges": range }).bytes, null, handle), "vkCreatePipelineLayout");
        this.#layout = handle[0];
    }

    /** The pipeline of a SPIR-V module (a Uint32Array), made the first time: { pipeline, layout }. */
    get(words) {
        const key = words.join(" ");
        if (!this.#pipelines.has(key)) {
            this.#pipelines.set(key, { "pipeline": this.#create(words), "layout": this.#layout });
        }
        return this.#pipelines.get(key);
    }

    destroy() {
        const { driver: { vk }, device } = this.#context;
        for (const { pipeline } of this.#pipelines.values()) {
            vk.vkDestroyPipeline(device, pipeline, null);
        }
        this.#pipelines.clear();
        vk.vkDestroyPipelineLayout(device, this.#layout, null);
    }

    #create(words) {
        const { driver: { vk, structure }, device } = this.#context;
        const code = new Uint32Array(new ArrayBuffer(words.byteLength));
        code.set(words);
        const handle = new BigUint64Array(1);
        check(vk.vkCreateShaderModule(device, structure("VkShaderModuleCreateInfo", { "codeSize": code.byteLength, "pCode": code }).bytes, null, handle), "vkCreateShaderModule");
        const [module] = handle;
        try {
            const info = structure("VkComputePipelineCreateInfo", {
                "stage.stage": STAGE_COMPUTE,
                "stage.module": module,
                "stage.pName": ENTRY,
                "layout": this.#layout,
                "basePipelineIndex": -1
            });
            check(vk.vkCreateComputePipelines(device, 0n, 1, info.bytes, null, handle), "vkCreateComputePipelines");
            return handle[0];
        } finally {
            // A pipeline keeps what it needs of its module.
            vk.vkDestroyShaderModule(device, module, null);
        }
    }
}
