// Finding WebGPU: browsers and Deno have it built in (navigator.gpu); Node uses the "webgpu"
// package (Dawn) if it is installed, loaded in a way that bundlers leave alone.

// The WebGPU entry point of this runtime, or null. Looked up once.
let pendingGPU = null;
export function findGPU() {
    pendingGPU ??= (async () => {
        if (globalThis.navigator?.gpu) {
            return globalThis.navigator.gpu;
        }
        if (typeof process === "object" && typeof process.versions?.node === "string") {
            try {
                // The name is put together when this runs, so that neither the minifier nor a
                // bundler sees a fixed module name: a browser bundle must not try to include
                // the package, and browsers never get here.
                const name = ["web", "gpu"].join("");
                const { create } = await import(/* webpackIgnore: true */ /* @vite-ignore */ name);
                return create([]);
            } catch {
                return null;
            }
        }
        return null;
    })();
    return pendingGPU;
}
