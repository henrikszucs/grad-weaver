// What the demos share: GradWeaver itself (the site's copy, lib/gradweaver.mjs, which the build
// writes) and one resource of the fastest backend the browser has, made when the first demo
// starts and kept while the site stays open. Also the files they fetch.

let ready = null;

/** Resolves to { gw, resource, backend }; the first call loads the library (about 0.5 MB). */
export function library() {
    ready ??= (async () => {
        const { "default": gw } = await import("../../lib/gradweaver.mjs");
        // "auto": WebGPU where the browser has it, else WebGL, else the CPU in WebAssembly.
        const resource = await gw.backend.addResource({ "backend": "auto" });
        const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend ?? "wasm";
        return { gw, resource, backend };
    })();
    ready.catch(() => {
        ready = null;
    });
    return ready;
}

const PLACES = {
    "webgpu": "your GPU, through WebGPU",
    "webgl2": "your GPU, through WebGL 2",
    "webgl": "your GPU, through WebGL",
    "wasm": "your CPU, in WebAssembly",
    "js": "your CPU, in JavaScript"
};

/** Where a backend runs, in words. */
export function placeOf(backend) {
    return PLACES[backend] ?? backend;
}

/** Fetches a file of the site; rejects with a message that names it. */
export async function fetched(path) {
    const response = await fetch(path);
    if (!response.ok) {
        throw new Error(`${path} could not be loaded (${response.status}).`);
    }
    return response;
}

/** Loads a saved model of demos/models/ onto the demos' resource. */
export async function loadModel(name) {
    const { gw, resource } = await library();
    const response = await fetched(`demos/models/${name}.gw`);
    return gw.model.load(response.body, { "resources": [resource] });
}

/** The softmax of a network's scores: chances from 0 to 1 that add up to 1. */
export function chances(scores) {
    const top = Math.max(...scores);
    const exps = Array.from(scores, (score) => Math.exp(score - top));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((value) => value / sum);
}
