// The other libraries of the speed demo, TensorFlow.js and ONNX Runtime Web, loaded from the
// jsDelivr CDN when a run first needs them: the only files of the site that it does not serve
// itself, since ONNX Runtime's WebAssembly alone is 15 to 29 MB (vendor/README.md says why the
// site keeps its own copies of everything else). Their versions are fixed, and each script is
// checked against its hash (subresource integrity) before it runs; the WebAssembly files those
// scripts fetch next to themselves are not covered by such a check.

const CDN = "https://cdn.jsdelivr.net/npm/";

export const TENSORFLOW_VERSION = "4.22.0";
export const ONNX_VERSION = "1.31.1";

const TENSORFLOW = `${CDN}@tensorflow/`;
const SCRIPTS = {
    "tf": [`${TENSORFLOW}tfjs@${TENSORFLOW_VERSION}/dist/tf.min.js`, "sha384-vE8hbVJ4lezako5rlvE7bY0BVzWlFhZncPlckrqNwcUQpVtgbENTgZ8TBbnPjZre"],
    "tf-webgpu": [`${TENSORFLOW}tfjs-backend-webgpu@${TENSORFLOW_VERSION}/dist/tf-backend-webgpu.min.js`, "sha384-0cz8Hmjyhn7MyeyzI7MSTOuEdxiSNiwpDDPakM6XjdtC/Fb5/qRxkmLrTJROQqjQ"],
    "tf-wasm": [`${TENSORFLOW}tfjs-backend-wasm@${TENSORFLOW_VERSION}/dist/tf-backend-wasm.min.js`, "sha384-8zJmraBl5B7v26aoZux6x4HhlWKyW2wD1RVC4LUkQxHS99ATPEvmsTL6D44t0Acv"],
    // ONNX Runtime's builds for one kind of backend each: its WebAssembly one (ort-wasm-simd-threaded.wasm,
    // 15 MB), and its WebGPU one (the WebAssembly built for WebGPU, .asyncify.wasm, 29 MB).
    "ort-wasm": [`${CDN}onnxruntime-web@${ONNX_VERSION}/dist/ort.wasm.min.js`, "sha384-tNxIwEqSlcdvKtUte98AsccPbDKM958LBXB/+3BLS42TTihXHKTWgdqPqXI/lot8"],
    "ort-webgpu": [`${CDN}onnxruntime-web@${ONNX_VERSION}/dist/ort.webgpu.min.js`, "sha384-vdDj+w5K0qlH8UgWJk1y/VQKvheIizpzLGonwCzeCc+ch0GiyjYbnJQvPvRKkbxn"]
};

/** What the other libraries download, in words, for the demo's page. */
export const DOWNLOADS = {
    "tfjs": "about 1.5 MB, and 0.3 MB for WebGPU, 0.6 MB for WebAssembly",
    "onnx": "about 15 MB for WebAssembly, 29 MB for WebGPU"
};

const loaded = new Map();

// Runs a script of SCRIPTS once; resolves when it has run.
function script(name) {
    if (!loaded.has(name)) {
        const [src, integrity] = SCRIPTS[name];
        const done = new Promise((resolve, reject) => {
            const element = document.createElement("script");
            Object.assign(element, { src, integrity, "crossOrigin": "anonymous" });
            element.addEventListener("load", resolve, { "once": true });
            element.addEventListener("error", () => reject(new Error(`${src} could not be loaded (offline, blocked, or not the file expected).`)), { "once": true });
            document.head.append(element);
        });
        done.catch(() => loaded.delete(name));
        loaded.set(name, done);
    }
    return loaded.get(name);
}

/** TensorFlow.js (its global, `tf`) with what `backend` needs ("webgpu", "webgl", "wasm", "cpu"). */
export async function tensorflow(backend) {
    await script("tf");
    if (backend === "webgpu") {
        await script("tf-webgpu");
    }
    if (backend === "wasm") {
        const first = !loaded.has("tf-wasm");
        await script("tf-wasm");
        if (first) {
            // Before the backend starts: its WebAssembly from the CDN, on one thread, as every
            // library's CPU backend here runs.
            globalThis.tf.wasm.setWasmPaths(`${TENSORFLOW}tfjs-backend-wasm@${TENSORFLOW_VERSION}/dist/`);
            globalThis.tf.wasm.setThreadsCount(1);
        }
    }
    return globalThis.tf;
}

const runtimes = new Map();

/** ONNX Runtime Web for `backend` ("webgpu" or "wasm"): its build for that kind, each its own. */
export function onnxRuntime(backend) {
    const name = backend === "webgpu" ? "ort-webgpu" : "ort-wasm";
    if (!runtimes.has(name)) {
        const made = script(name).then(() => {
            // Each build sets the global `ort`: it is taken before the other build replaces it.
            const ort = globalThis.ort;
            ort.env.wasm.wasmPaths = `${CDN}onnxruntime-web@${ONNX_VERSION}/dist/`;
            ort.env.wasm.numThreads = 1;
            return ort;
        });
        made.catch(() => runtimes.delete(name));
        runtimes.set(name, made);
    }
    return runtimes.get(name);
}
