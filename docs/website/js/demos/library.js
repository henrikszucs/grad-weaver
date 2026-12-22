// What the demos share: GradWeaver itself (the site's copy, lib/gradweaver.mjs, which the build
// writes) and one resource of the fastest backend the browser has, made when a demo first asks
// for it and freed when its page is left (release()), with everything on it. Also the files they
// fetch.

let ready = null;
// Whether a demo is shown: a demo still at work after its page was left gets no new resource.
let open = false;

/** A demo's page is shown: library() may make a resource. */
export function openLibrary() {
    open = true;
}

/**
 * A demo's page was left: frees the resource and everything on it (the demo's models and
 * tensors), so that the GPU's memory is given back. The library's code stays loaded.
 */
export async function releaseLibrary() {
    open = false;
    const made = ready;
    ready = null;
    const { gw, resource } = await made?.catch(() => null) ?? {};
    if (resource !== undefined && gw.backend.listResources().some((info) => info.id === resource)) {
        await gw.backend.removeResource(resource);
    }
}

/**
 * Resolves to { gw, resource, backend }; the first call loads the library (about 0.8 MB). A demo
 * whose network is small asks for "wasm", the CPU, which is quicker there than any GPU.
 */
export function library(wanted = "auto") {
    if (!open) {
        return Promise.reject(new Error("The demo was closed."));
    }
    ready ??= (async () => {
        const { "default": gw } = await import("../../lib/gradweaver.mjs");
        // "auto": WebGPU where the browser has it, else WebGL, else the CPU in WebAssembly.
        const resource = await gw.backend.addResource({ "backend": wanted });
        const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend ?? "wasm";
        return { gw, resource, backend };
    })();
    const made = ready;
    made.catch(() => {
        if (ready === made) {
            ready = null;
        }
    });
    return made;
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
    return gw.model.import(response.body, { "resources": [resource] });
}

/** The softmax of a network's scores: chances from 0 to 1 that add up to 1. */
export function chances(scores) {
    const top = Math.max(...scores);
    const exps = Array.from(scores, (score) => Math.exp(score - top));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((value) => value / sum);
}
