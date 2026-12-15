// WebGL cases: fixed bugs of the "webgl2" and "webgl" backends, each kept by a case.

import gw from "../../../src/index.js";
import { applicationContext } from "../../../src/backend/webgl/context.js";
import { WebGlDevice } from "../../../src/backend/webgl/device/index.js";
import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { agree, caseList, check, compare, kernelsOf, newGraph, rejects, same, throws } from "../webgpu/checks.js";
import { checkpointResumes } from "../../helpers/file-models.js";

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
// cases/webgpu/edge-cases.js). The device marks them handled. And a submit on a lost context left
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
        const host = new gw.data.Tensor(new Float32Array(8), [1, 2, 4]);
        const tensor = await host.to(resource);
        host.dispose();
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

// A device kept every program it ever compiled until it was removed: each batch size of a step
// and each model has programs of its own (shapes are constants of a shader), and freeing a plan
// or a model gave back its textures and none of them. It keeps the ones used most recently, up to
// a limit, and a plan whose program was released compiles it again by using it.
add("a device keeps no more programs than its limit, and compiles a released one again where it is used", async ({ backend, options }) => {
    const LIMIT = 6;
    const gl = newCanvas().getContext(backend);
    const live = new Set();
    let made = 0;
    const [create, remove] = [gl.createProgram.bind(gl), gl.deleteProgram.bind(gl)];
    gl.createProgram = () => {
        const program = create();
        live.add(program);
        made += 1;
        return program;
    };
    gl.deleteProgram = (program) => {
        live.delete(program);
        remove(program);
    };
    const context = applicationContext(gl, backend === "webgl2" ? 2 : 1);
    const texels = backend === "webgl2" ? "words" : (options.texels ?? (context.rendersFloats ? "floats" : "bytes"));
    const device = new WebGlDevice("edge-programs", context, { texels, "drawBuffers": 1, "programLimit": LIMIT });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    // Three kernels, and so three programs or more, for each batch size.
    const step = () => new Executable(graph, { "fetches": [ops.reduceSum(x, [1]), ops.transpose(x), ops.mul(x, 2)] }, { backend, device, "resource": "edge-programs" });
    const [executable, second] = [step(), step()];
    const variables = new DeviceVariableStore(graph, device);
    const runAt = async (which, batch) => {
        const values = Float32Array.from({ "length": batch * 4 }, (_, k) => k - 3);
        const tensor = new gw.data.Tensor(values, [batch, 4]);
        const [sums, transposed, doubled] = await which.run({ "feeds": { "x": tensor }, variables });
        const rows = Array.from({ "length": batch }, (_, row) => Array.from(values.slice(row * 4, row * 4 + 4)));
        same(Array.from(await sums.data()), rows.map((row) => row.reduce((sum, value) => sum + value, 0)), `sums of ${batch} rows`);
        same(Array.from(await transposed.data()), [0, 1, 2, 3].flatMap((column) => rows.map((row) => row[column])), `the transpose of ${batch} rows`);
        same(Array.from(await doubled.data()), Array.from(values, (value) => value * 2), `twice ${batch} rows`);
        [tensor, sums, transposed, doubled].forEach((each) => each.dispose());
        check(live.size <= LIMIT, `${live.size} programs are kept after a batch of ${batch}, above the limit of ${LIMIT}`);
    };
    try {
        // Plans of four batch sizes are kept at a time: going back to a size finds its plan, whose
        // programs were released meanwhile.
        for (const batch of [1, 2, 3, 4, 1, 2, 5, 6, 7, 3, 1, 8, 9]) {
            await runAt(executable, batch);
        }
        check(made > LIMIT, `only ${made} programs were compiled: the limit of ${LIMIT} was never reached`);
        // A second step of the same shaders asks for sources whose released programs the first
        // step's plan still holds: each source keeps one program, which the two take in turn.
        for (const which of [second, executable, second, executable]) {
            await runAt(which, 1);
        }
    } finally {
        executable.dispose();
        second.dispose();
        variables.dispose();
        device.destroy();
        same(live.size, 0, "programs left by the removed device");
        close(gl);
    }
});

// The outputs of a device's last draw stay attached to its framebuffer, and a context keeps the
// memory of a deleted texture that a framebuffer which is not bound has attached: a freed buffer
// kept its memory until the device's next draw, and so did the application's own texture after
// toPixels() into it. Both are detached, with the framebuffer the application bound left bound.
add("a texture freed after the last draw into it, and the application's after toPixels(), is detached", async ({ backend, options }) => {
    const gl = newCanvas().getContext(backend);
    const framebuffers = [];
    const createFramebuffer = gl.createFramebuffer.bind(gl);
    gl.createFramebuffer = () => {
        framebuffers.push(createFramebuffer());
        return framebuffers.at(-1);
    };
    // What the device's framebuffers have attached as their first output.
    const attached = () => framebuffers.map((framebuffer) => {
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        const type = gl.getFramebufferAttachmentParameter(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return type === gl.NONE ? "nothing" : "a texture";
    });
    const device = await MODULES[backend].createDevice({ "resource": "edge-attached", "device": gl, options });
    const mine = gl.createFramebuffer();
    framebuffers.pop();
    try {
        const bytes = device.byteLength("float32", 4);
        const [from, to] = [device.allocate(bytes), device.allocate(bytes)];
        device.write(from, new Float32Array([1, 2, 3, 4]), "float32");
        device.copy(from, to, bytes);
        await device.submit();
        // The application draws on its own framebuffer between the device's calls.
        gl.bindFramebuffer(gl.FRAMEBUFFER, mine);
        device.free(to);
        check(gl.getParameter(gl.FRAMEBUFFER_BINDING) === mine, "freeing a buffer left another framebuffer bound than the application's");
        same(attached(), framebuffers.map(() => "nothing"), "attached after the copy's target is freed");
        device.free(from);

        const resource = await gw.backend.addResource({ backend, "device": gl, options });
        try {
            const texture = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            const host = new gw.data.Tensor(new Float32Array([10, 20, 30, 255, 40, 50, 60, 255]), [1, 2, 4]);
            const tensor = await host.to(resource);
            host.dispose();
            await tensor.toPixels({ texture, "width": 2, "height": 1 });
            same(attached(), framebuffers.map(() => "nothing"), "attached after toPixels() into the application's texture");
            tensor.dispose();
            gl.deleteTexture(texture);
        } finally {
            await gw.backend.removeResource(resource);
        }
        same(gl.getError(), gl.NO_ERROR, "the context's error");
    } finally {
        device.destroy();
        close(gl);
    }
});

// Dithering is on in a new WebGL context, and free to change the bytes a draw writes into an
// 8-bit texture: the texels of bytes, which must be the bytes of each float32, and the pixels of
// toPixels(). The device never turned it off; it does, in its own context and before each draw
// in the application's.
add("a device draws without dithering, also where the application turned it on again", async ({ backend, options }) => {
    const gl = newCanvas().getContext(backend);
    const device = await MODULES[backend].createDevice({ "resource": "edge-dither", "device": gl, options });
    try {
        check(!gl.isEnabled(gl.DITHER), "dithering is on once the device is made");
        gl.enable(gl.DITHER);
        const bytes = device.byteLength("float32", 4);
        const [from, to] = [device.allocate(bytes), device.allocate(bytes)];
        device.write(from, new Float32Array([1, 2, 3, 4]), "float32");
        device.copy(from, to, bytes);
        check(!gl.isEnabled(gl.DITHER), "dithering is on after a draw");
        const read = device.read(to, "float32", 4);
        await device.submit();
        same(Array.from(await read), [1, 2, 3, 4], "the values copied");
    } finally {
        device.destroy();
        close(gl);
    }
});

// A copy of a whole texture into one as wide (a variable into its staging or a plan's memory)
// compiled a program for each size of texture, 4 of the 30 that a small model's training
// compiled, and a copy of a range one for each size of the target: the sizes are uniforms now,
// one program serves the first kind, and one the second for each size of the source.
add("copies of textures of several sizes share their programs", async ({ backend, options }) => {
    const gl = newCanvas().getContext(backend);
    let made = 0;
    const create = gl.createProgram.bind(gl);
    gl.createProgram = () => {
        made += 1;
        return create();
    };
    const context = applicationContext(gl, backend === "webgl2" ? 2 : 1);
    const texels = backend === "webgl2" ? "words" : (options.texels ?? (context.rendersFloats ? "floats" : "bytes"));
    const device = new WebGlDevice("edge-copies", context, { texels });
    const values = (count, start) => Float32Array.from({ "length": count }, (_, k) => start + k);
    const filled = (count, start) => {
        const buffer = device.allocate(device.byteLength("float32", count));
        device.write(buffer, values(count, start), "float32");
        return buffer;
    };
    const buffers = [];
    try {
        // Whole textures of two sizes (and so two widths) into others of as many.
        for (const count of [5, 1000]) {
            const [from, to] = [filled(count, 1), filled(count, -count)];
            buffers.push(from, to);
            device.copy(from, to, device.byteLength("float32", count));
            const read = device.read(to, "float32", count);
            await device.submit();
            same(Array.from(await read), Array.from(values(count, 1)), `the copy of ${count} values`);
        }
        same(made, 1, "programs of the copies of whole textures of two sizes");
        // Three values of one source into textures of two sizes, from their third value on.
        const source = filled(5, 1);
        buffers.push(source);
        for (const count of [7, 1000]) {
            const target = filled(count, -count);
            buffers.push(target);
            device.copy(source, target, device.byteLength("float32", 3), device.byteLength("float32", 1), device.byteLength("float32", 2));
            const read = device.read(target, "float32", count);
            await device.submit();
            const expected = Array.from(values(count, -count));
            expected.splice(2, 3, 2, 3, 4);
            same(Array.from(await read), expected, `three values copied into a texture of ${count}`);
        }
        same(made, 2, "programs of the copies of whole textures, and of ranges into textures of two sizes");
    } finally {
        buffers.forEach((buffer) => device.free(buffer));
        device.destroy();
        close(gl);
    }
});

// A read on WebGL 2 waited for its fence, which browsers say has passed late (Firefox some 5 ms
// after the work), and a prediction of a one-unit model took 5.9 ms in Firefox. A read that waits
// alone (nothing recorded in the task after its submit) is now taken at once, without looking at
// its fence; one that the next step's work follows (training) still waits for the fence, so that
// the page does not wait meanwhile. WebGL 1 has no fences, and reads at once.
add("a read that waits alone is taken without waiting for its fence, and one that work follows waits for it", async ({ backend, options }) => {
    if (backend !== "webgl2") {
        return;
    }
    const gl = newCanvas().getContext(backend);
    let looks = 0;
    const clientWaitSync = gl.clientWaitSync.bind(gl);
    gl.clientWaitSync = (...args) => {
        looks += 1;
        return clientWaitSync(...args);
    };
    const device = await MODULES[backend].createDevice({ "resource": "edge-alone", "device": gl, options });
    try {
        const bytes = device.byteLength("float32", 4);
        const [from, to, other] = [device.allocate(bytes), device.allocate(bytes), device.allocate(bytes)];
        device.write(from, new Float32Array([1, 2, 3, 4]), "float32");
        device.copy(from, to, bytes);
        const alone = device.read(to, "float32", 4);
        await device.submit();
        same(Array.from(await alone), [1, 2, 3, 4], "the values read alone");
        same(looks, 0, "looks at the fence of a read that waits alone");
        // The next work is recorded while the read waits, as a training step's is; it writes the
        // texture read, which the read took as it was.
        const followed = device.read(to, "float32", 4);
        const sent = device.submit();
        device.write(to, new Float32Array([5, 6, 7, 8]), "float32");
        device.copy(to, other, bytes);
        await sent;
        same(Array.from(await followed), [1, 2, 3, 4], "the values of a read that work followed");
        check(looks > 0, "the fence of a read that work followed was never looked at");
        const after = device.read(other, "float32", 4);
        await device.submit();
        same(Array.from(await after), [5, 6, 7, 8], "the values of the work that followed");
    } finally {
        device.destroy();
        close(gl);
    }
});

// concat read every input in one draw, and a draw reads at most MAX_TEXTURE_IMAGE_UNITS textures
// (16 on most GPUs): a concat of more did not compile, and so a recurrent layer of more than 16
// steps did not train (its gradient joins a part per step; with returnSequences its output too).
// It is drawn in passes of as many inputs as a draw reads.
add("a concat of more inputs than a draw reads is drawn in passes, and a recurrent layer of 40 steps trains", async ({ backend, options }) => {
    // A device of its own: the cases before this one opened contexts, and Firefox and WebKit lose
    // a page's oldest (the shared devices') sooner than Chromium does.
    const device = await MODULES[backend].createDevice({ "resource": "edge-concat", options });
    try {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 2]);
        const y = ops.input("y", [2, 3]);
        const many = Array.from({ "length": device.maxBindings + 3 }, (_, index) => ops.add(x, index));
        const rows = Array.from({ "length": device.maxBindings + 5 }, (_, index) => ops.mul(y, index));
        const step = { "fetches": [ops.concat(many, 1), ops.concat([...rows, ops.slice(y, 0, 0, 0), y], 0)] };
        const results = await compare(device, graph, step, { "x": [[1, 2, 3, 4], [2, 2]], "y": [[1, -2, 3, 0.5, 5, 6], [2, 3]] }, { "exact": true, backend });
        check(results[0].length === 4 * many.length, "every input is in the result");
        check(kernelsOf(device, graph, step, 2, {}, backend).nodes.filter((node) => node.op === "concat").every((node) => node.kernel === `${backend}.concat.direct`), "the concats run on the GPU");
    } finally {
        device.destroy();
    }
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        const trained = [];
        for (const resource of [cpu, gpu]) {
            const input = new gw.layers.Input({ "shape": [40, 3] });
            const lstm = new gw.layers.LSTM({ "units": 4, "returnSequences": true, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 1 }), "recurrentInitializer": new gw.initializers.Orthogonal({ "seed": 2 }) }).connect(input);
            const output = new gw.layers.Dense({ "units": 1, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 3 }) }).connect(lstm);
            const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource] });
            const data = new gw.data.Dataset(async (i) => ({
                "x": new gw.data.Tensor(Array.from({ "length": 120 }, (_, k) => Math.sin(i + k / 7)), [40, 3]),
                "y": new gw.data.Tensor(Array.from({ "length": 40 }, (_, k) => Math.cos(i + k / 5)), [40, 1])
            }), { "batch": 4 });
            data.add(0, 1, 2, 3, 4, 5, 6, 7);
            const logs = await model.fit(data, { "epochs": 2 });
            trained.push(logs.map((epoch) => epoch.losses.train[0]));
            data.dispose();
            await model.dispose();
        }
        agree(trained[1], trained[0], "float32", 1e-4, "the losses of the GPU");
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

// A checkpoint's values were all written to the device as they were loaded, also those of a dtype
// it cannot hold: the float64 state of Nadam and of accumulated gradients made the import throw a
// TypeError on "webgl2" (and "webgpu"), and was rounded to float32 on "webgl". They stay on the
// host, as placement keeps them.
add("a checkpoint with float64 state of its optimizer (Nadam, accumulated gradients) resumes on the GPU", async ({ backend }) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        await checkpointResumes(cpu, gpu, () => new gw.optimizers.Nadam({ "learningRate": 0.01 }));
        await checkpointResumes(cpu, gpu, () => new gw.optimizers.Adam({ "learningRate": 0.01, "accumulationSteps": 2 }));
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

// A context keeps one error flag of each kind, and gl.getError() gave a submit one of them: two
// flags failed two submits, the second for work that was fine. A buffer freed before work used it
// (a tensor disposed in the tick that asked for its values) failed with a bare WebGL error code;
// it is refused by name, as on WebGPU.
add("a submit takes every error flag of the context, and a freed buffer is refused by name", async ({ backend, options }) => {
    const gl = newCanvas().getContext(backend);
    const device = await MODULES[backend].createDevice({ "resource": "edge-errors", "device": gl, options });
    try {
        const [a, b] = [device.allocate(device.byteLength("float32", 4)), device.allocate(device.byteLength("float32", 4))];
        device.write(a, new Float32Array([1, 2, 3, 4]), "float32");
        // Two flags of the application's: an unknown capability and a negative viewport (Chromium
        // and WebKit keep both, in either order; Firefox the first alone, which WebGL allows).
        gl.enable(0x1234);
        gl.viewport(0, 0, -1, -1);
        await rejects(device.submit(), (error) => /WebGL reported error (0x50[01](, )?)+ for work/.test(error.message), "the submit after both flags");
        device.copy(a, b, device.byteLength("float32", 4));
        const read = device.read(b, "float32", 4);
        await device.submit();
        same(Array.from(await read), [1, 2, 3, 4], "the next submit, and its read");
        device.free(b);
        const freed = (error) => /was used after it was freed/.test(error.message);
        throws(() => device.read(b, "float32", 4), freed, "a read of a freed buffer");
        throws(() => device.copy(a, b, 16), freed, "a copy into a freed buffer");
        throws(() => device.write(b, new Float32Array(4), "float32"), freed, "a write into a freed buffer");
        await device.submit();
    } finally {
        device.destroy();
        close(gl);
    }
    const resource = await gw.backend.addResource({ backend, options });
    try {
        const tensor = await new gw.data.Tensor(new Float32Array([1, 2, 3, 4]), [4]).to(resource);
        const values = tensor.data();
        tensor.dispose();
        await rejects(values, (error) => /was used after it was freed/.test(error.message), "data() of a tensor disposed at once");
        const again = await new gw.data.Tensor(new Float32Array([5, 6]), [2]).to(resource);
        same(Array.from(await again.data()), [5, 6], "later work");
        again.dispose();
    } finally {
        await gw.backend.removeResource(resource);
    }
});

// A value larger than a texture holds (or than "webgl" holds: 2^24 values) was refused as memory
// that "could not" be allocated; it says what the limit is and what to do. The memory limit is
// asked before the texture is made, and a plan's scratch textures made before one that fails are
// freed (they stayed allocated and counted until the resource was removed).
add("a value larger than the device holds is refused by name, and leaves nothing allocated", async ({ backend, options }) => {
    const device = await MODULES[backend].createDevice({ "resource": "edge-large", options });
    try {
        const size = device.target.maxTextureSize;
        const tooMany = backend === "webgl" ? 2 ** 24 + 1 : (size + 1) * size;
        const named = (error) => error.name === "OutOfMemoryError" && (backend === "webgl" ? /2\^24/.test(error.message) : error.message.includes(`${size} x ${size}`)) && /smaller batch/.test(error.message);
        throws(() => device.allocate(device.byteLength("float32", tooMany)), named, "a value too large");
        throws(() => device.allocateScratch([{ "byteLength": 64 }, { "byteLength": device.byteLength("float32", tooMany) }]), named, "scratch, one part too large");
        same(gw.memory().bytes["edge-large"] ?? 0, 0, "the bytes allocated afterwards");
    } finally {
        device.destroy();
    }
});

// The application's pixel store was reset for uploads but for its alignment and colour-space
// conversion: an alignment of 8 (three.js's unpackAlignment) failed an image of an odd width, and a
// conversion turned off decoded it otherwise than the host. And a context that the application
// had already lost was refused as one without float32.
add("an image of an odd width uploads into the application's context whatever its pixel store, and a lost one is refused as lost", async ({ backend, options }) => {
    const gl = newCanvas().getContext(backend);
    const resource = await gw.backend.addResource({ backend, "device": gl, options });
    try {
        const image = { "data": Uint8ClampedArray.from({ "length": 3 * 2 * 4 }, (_, index) => (index * 37) % 256), "width": 3, "height": 2 };
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 8);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        const [onGpu, onHost] = [await gw.data.Tensor.fromPixels(image, { resource }), await gw.data.Tensor.fromPixels(image)];
        same(Array.from(await onGpu.data()), Array.from(await onHost.data()), "the pixels");
        [onGpu, onHost].forEach((tensor) => tensor.dispose());
    } finally {
        await gw.backend.removeResource(resource);
    }
    close(gl);
    await rejects(gw.backend.addResource({ backend, "device": gl, options }), (error) => /is lost/.test(error.message), "a lost context");
});

// "auto" passed over a device its probe refused, but stopped at one that could not be made (a
// context the browser no longer gives, after a GPU reset): it goes on to the next backend.
add("\"auto\" goes on to the next backend where a WebGL device cannot be made", async ({ backend }) => {
    const module = MODULES[backend];
    const { createDevice } = module;
    const [isAvailable, gpuAvailable] = [module.isAvailable, webgpu.isAvailable];
    module.isAvailable = async () => true;
    module.createDevice = async () => {
        throw new Error(`WebGL with what the "${backend}" backend needs is not available in this runtime.`);
    };
    webgpu.isAvailable = async () => false;
    try {
        const resource = await gw.backend.addResource({ "backend": "auto" });
        const chosen = gw.backend.listResources().find((each) => each.id === resource).backend;
        check(chosen !== backend, `"auto" chose ${chosen}`);
        await gw.backend.removeResource(resource);
    } finally {
        Object.assign(module, { createDevice, isAvailable });
        webgpu.isAvailable = gpuAvailable;
    }
});
