// The backends a model of the zoo runs on: the CPU backend (the default one, helpers.js's CPU, with
// threads, whose results are the same for any number of them) and each GPU backend that Node has
// here: "webgpu" (Dawn, the webgpu package), "vulkan" and "cuda" (Node 26.9 or later). A GPU that
// is not here is a skip, under GRADWEAVER_STRICT too, since CI has none.

import { availableParallelism } from "node:os";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";

const GPUS = ["webgpu", "vulkan", "cuda"];

/**
 * The precisions a model is compared in on `backend`: float64, where PyTorch's runs part least
 * (PyTorch's float32 runs part from its float64 within a few steps), except on "webgpu", which
 * runs float64 on the host; float32; and bfloat16 on the GPUs, where 16-bit training is done (on
 * the CPU backends it takes ResNet-18 14 times as long as float32); with `float16`, float16 on
 * the GPUs too, which trains with loss scaling beside PyTorch's GradScaler.
 */
export function precisionsOn(backend, { float16 = false } = {}) {
    if (!GPUS.includes(backend)) {
        return ["float64", "float32"];
    }
    return [...(backend === "webgpu" ? [] : ["float64"]), "float32", "bfloat16", ...(float16 ? ["float16"] : [])];
}

/** The precisions that the backends here (zooBackends()'s) compare in, for the PyTorch side. */
export const precisionsOf = (backends, options) => [...new Set(backends.filter(({ skip }) => !skip).flatMap(({ backend }) => precisionsOn(backend, options)))];

/** The backends, each { backend, options, skip }: `skip` false, or why it is not here. */
export async function zooBackends() {
    const threads = Math.min(8, availableParallelism());
    const gpus = await Promise.all(GPUS.map(async (backend) => ({
        backend,
        "options": {},
        "skip": (await gw.backend.isAvailable(backend)) ? false : `no "${backend}" device here`
    })));
    return [{ "backend": CPU.name, "options": { threads }, "skip": false }, ...gpus];
}
