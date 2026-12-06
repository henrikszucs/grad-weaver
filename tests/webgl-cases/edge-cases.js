// WebGL cases: fixed bugs of the "webgl2" and "webgl" backends, each kept by a case.

import gw from "../../src/index.js";
import { webgl, webgl2 } from "../../src/backend/webgl/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../src/core/runtime/variables/index.js";
import { caseList, check, newGraph, rejects, same } from "../webgpu-cases/checks.js";

export const { cases, add } = caseList();

const MODULES = { webgl2, webgl };
const newCanvas = () => (typeof OffscreenCanvas === "function" ? new OffscreenCanvas(4, 4) : document.createElement("canvas"));
const isLost = (error) => error instanceof gw.errors.ResourceLostError;
// Frees a case's context now: a browser keeps only a few at once, and loses the oldest for more.
const close = (gl) => gl.getExtension("WEBGL_lose_context")?.loseContext();

// Runs `action` and gives the rejections nothing handled meanwhile.
async function unhandledDuring(action) {
    const unhandled = [];
    const onEvent = (event) => {
        unhandled.push(event.reason);
        event.preventDefault();
    };
    globalThis.addEventListener?.("unhandledrejection", onEvent);
    try {
        await action();
        // Long enough for an unhandled rejection to be reported.
        await new Promise((resolve) => setTimeout(resolve, 50));
    } finally {
        globalThis.removeEventListener?.("unhandledrejection", onEvent);
    }
    return unhandled;
}

// A step's reads are rejected with its submit's error where the submit fails; a step that stops
// at the failed submit never awaited them, and they were unhandled rejections (as on WebGPU:
// webgpu-cases/edge-cases.js). The device marks them handled. And a submit on a lost context left
// the reads asked for before it pending for good, and rejected reads with another error than
// its own: now both reject with the one ResourceLostError.
add("a step whose submit fails leaves none of its reads an unhandled rejection, removed or lost", async ({ backend, options }) => {
    for (const how of ["removed", "lost"]) {
        const resource = `edge-reads-${how}`;
        const gl = newCanvas().getContext(backend);
        const real = await MODULES[backend].createDevice({ resource, "device": gl, options });
        // The device as the step sees it, whose submit() removes it, or loses its context, first.
        const device = new Proxy(real, {
            get(target, name) {
                if (name === "submit") {
                    return () => {
                        if (how === "removed") {
                            target.destroy();
                        } else {
                            gl.getExtension("WEBGL_lose_context").loseContext();
                        }
                        return target.submit();
                    };
                }
                const value = Reflect.get(target, name, target);
                return typeof value === "function" ? value.bind(target) : value;
            }
        });
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 4]);
        const executable = new Executable(graph, { "fetches": [ops.mul(x, 2), ops.add(x, 1)] }, { backend, device, resource });
        const tensor = new gw.data.Tensor(new Float32Array(8), [2, 4]);
        try {
            const unhandled = await unhandledDuring(() => rejects(executable.run({ "feeds": { "x": tensor }, "variables": new DeviceVariableStore(graph, device) }), isLost, `the step, ${how}`));
            check(unhandled.length === 0, `${how}: unhandled rejections: ${unhandled.map((reason) => reason?.message ?? reason).join("; ")}`);
        } finally {
            tensor.dispose();
            executable.dispose();
            real.destroy();
            close(gl);
        }
        // A read and the submit after it reject with the same error, of the lost resource.
        const other = newCanvas().getContext(backend);
        const lost = await MODULES[backend].createDevice({ "resource": `${resource}-2`, "device": other, options });
        try {
            const buffer = lost.allocate(lost.byteLength("float32", 4));
            lost.write(buffer, new Float32Array([1, 2, 3, 4]), "float32");
            const read = lost.read(buffer, "float32", 4);
            if (how === "removed") {
                lost.destroy();
            } else {
                other.getExtension("WEBGL_lose_context").loseContext();
            }
            const errors = [];
            await rejects(lost.submit(), (error) => errors.push(error) && isLost(error), `${how}: the submit`);
            await rejects(read, (error) => errors.push(error) && isLost(error), `${how}: the read asked for before it`);
            same(errors[0].message, errors[1].message, `${how}: one error for both`);
        } finally {
            lost.destroy();
            close(other);
        }
    }
});

// A lost context knows none of its textures and buffers (isTexture() and isBuffer() are false):
// fromPixels(), toPixels(), fromBuffer() and toBuffer() said that the texture or the buffer was
// not the resource's context's, a TypeError. They reject with ResourceLostError.
add("a lost context is a ResourceLostError for pixels and buffers, not a texture or buffer of another context", async ({ backend, options }) => {
    const canvas = newCanvas();
    [canvas.width, canvas.height] = [2, 1];
    const gl = canvas.getContext(backend);
    const resource = await gw.backend.addResource({ backend, "device": gl, options });
    try {
        const texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(8));
        const buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(8), gl.STATIC_DRAW);
        const tensor = await new gw.data.Tensor(new Float32Array(8), [1, 2, 4]).to(resource);
        gl.getExtension("WEBGL_lose_context").loseContext();
        await rejects(gw.data.Tensor.fromPixels({ texture, "width": 2, "height": 1 }, { resource, "channels": 4 }), isLost, "fromPixels() of a texture");
        await rejects(gw.data.Tensor.fromPixels({ "data": new Uint8Array(8), "width": 2, "height": 1 }, { resource, "channels": 4 }), isLost, "fromPixels() of an ImageData");
        await rejects(tensor.toPixels({ texture, "width": 2, "height": 1 }), isLost, "toPixels() into a texture");
        await rejects(tensor.toPixels(canvas), isLost, "toPixels() into the canvas");
        if (backend === "webgl2") {
            await rejects(gw.data.Tensor.fromBuffer(buffer, [8], { resource }), isLost, "fromBuffer()");
            await rejects(tensor.toBuffer(buffer), isLost, "toBuffer()");
        }
        tensor.dispose();
    } finally {
        await gw.backend.removeResource(resource);
        close(gl);
    }
});

// The device listened for its context's loss on the canvas and never stopped: each resource added
// and removed in an application's context left a listener, which kept the removed device.
add("a removed resource no longer listens for its context's loss", async ({ backend, options }) => {
    const canvas = newCanvas();
    const gl = canvas.getContext(backend);
    const listening = new Set();
    const [addListener, removeListener] = [canvas.addEventListener, canvas.removeEventListener];
    canvas.addEventListener = (type, listener, ...rest) => {
        if (type === "webglcontextlost") {
            listening.add(listener);
        }
        return addListener.call(canvas, type, listener, ...rest);
    };
    canvas.removeEventListener = (type, listener, ...rest) => {
        if (type === "webglcontextlost") {
            listening.delete(listener);
        }
        return removeListener.call(canvas, type, listener, ...rest);
    };
    for (let round = 0; round < 3; round++) {
        const resource = await gw.backend.addResource({ backend, "device": gl, options });
        same(listening.size, 1, "while the resource is there");
        await gw.backend.removeResource(resource);
        same(listening.size, 0, "once it is removed");
    }
    check(!gl.isContextLost(), "the application's context stays open");
    close(gl);
});
