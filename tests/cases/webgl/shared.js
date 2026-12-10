// WebGL cases: a resource in the application's own context (the `device` option), which the
// application draws with too. Models train there as on the CPU whatever state the application
// leaves between the steps; a canvas lends its context, or gets one; the context stays the
// application's after the resource is removed; and the objects the option does not take.

import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { agree, caseList, check, rejects } from "../webgpu/checks.js";
import { trainOn } from "./training.js";

export const { cases, add } = caseList();

const NAMES = { "webgl2": "webgl2", "webgl": "webgl" };
const newCanvas = () => (typeof OffscreenCanvas === "function" ? new OffscreenCanvas(4, 4) : document.createElement("canvas"));

// The state an application may leave in its context: each thing the device's draws, uploads and
// reads rely on, set otherwise, and its own objects bound (`objects` from appObjects()).
function messUp(gl, objects) {
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.FRONT_AND_BACK);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, 1, 1);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.NEVER);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilFunc(gl.NEVER, 0, 0);
    gl.colorMask(false, false, false, false);
    gl.viewport(0, 0, 1, 1);
    gl.useProgram(objects.program);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, objects.texture);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindBuffer(gl.ARRAY_BUFFER, objects.short);
    // A vertex array whose attributes point into a buffer of one byte: a draw of three vertices
    // with it fails.
    objects.bindArray(objects.array);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 8);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 8);
    if (typeof gl.createVertexArray === "function") {
        gl.enable(gl.RASTERIZER_DISCARD);
        // Linear filtering, which leaves a texture of integers incomplete.
        for (let unit = 0; unit < 4; unit++) {
            gl.bindSampler(unit, objects.sampler);
        }
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, objects.pixels);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, objects.pixels);
        for (const name of ["UNPACK_ROW_LENGTH", "UNPACK_SKIP_ROWS", "UNPACK_SKIP_PIXELS", "PACK_ROW_LENGTH", "PACK_SKIP_ROWS", "PACK_SKIP_PIXELS"]) {
            gl.pixelStorei(gl[name], 3);
        }
    }
}

// What the application has made in its context: a program, a texture, a buffer of pixels, a
// buffer of one byte and a vertex array whose attributes 0 and 1 read it; on WebGL 2, a sampler.
function appObjects(gl) {
    const shader = (type, source) => {
        const made = gl.createShader(type);
        gl.shaderSource(made, source);
        gl.compileShader(made);
        return made;
    };
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, "attribute vec2 a; attribute vec2 b; void main() { gl_Position = vec4(a + b, 0.0, 1.0); }"));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, "precision mediump float; void main() { gl_FragColor = vec4(1.0); }"));
    gl.linkProgram(program);
    const texture = gl.createTexture();
    const short = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, short);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(1), gl.STATIC_DRAW);
    const pixels = gl.createBuffer();
    let sampler = null;
    if (typeof gl.createVertexArray === "function") {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pixels);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, 1 << 16, gl.STREAM_READ);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        sampler = gl.createSampler();
        gl.samplerParameteri(sampler, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.samplerParameteri(sampler, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    }
    const arrays = typeof gl.createVertexArray === "function" ? gl : gl.getExtension("OES_vertex_array_object");
    const create = () => (arrays === gl ? gl.createVertexArray() : arrays?.createVertexArrayOES() ?? null);
    const bindArray = (array) => (arrays === gl ? gl.bindVertexArray(array) : arrays?.bindVertexArrayOES(array));
    // With no vertex arrays (WebGL 1 without the extension), the context's own attributes.
    const array = create();
    bindArray(array);
    for (const index of [0, 1]) {
        gl.enableVertexAttribArray(index);
        gl.vertexAttribPointer(index, 2, gl.FLOAT, false, 0, 0);
    }
    bindArray(null);
    return { program, texture, short, pixels, sampler, array, bindArray };
}

// Sets the state the application draws with again, clears the canvas to green and reads a pixel
// of it: the context still draws for the application.
function stillDraws(gl, objects) {
    objects.bindArray(null);
    gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(true, true, true, true);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
    if (typeof gl.createVertexArray === "function") {
        gl.disable(gl.RASTERIZER_DISCARD);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        ["PACK_ROW_LENGTH", "PACK_SKIP_ROWS", "PACK_SKIP_PIXELS"].forEach((name) => gl.pixelStorei(gl[name], 0));
    }
    gl.clearColor(0, 1, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const pixel = new Uint8Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return !gl.isContextLost() && gl.getError() === gl.NO_ERROR && pixel[0] === 0 && pixel[1] === 255;
}

// A Dense network of the README's kind, and its samples.
function readmeModel() {
    const random = new Random(5, "shared context");
    const samples = Array.from({ "length": 64 }, () => {
        const x = Array.from({ "length": 32 }, () => random.uniform());
        return { x, "y": Array.from({ "length": 4 }, (_, j) => x.slice(j * 8, j * 8 + 8).reduce((sum, value) => sum + value, 0) / 8) };
    });
    const layers = () => {
        const input = new gw.layers.Input({ "shape": [32] });
        const dense = new gw.layers.Dense({ "units": 32, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }) }).connect(input);
        return { input, "output": new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 8 }) }).connect(dense) };
    };
    return { samples, layers, "options": { "shape": [32], "loss": () => new gw.losses.MeanSquaredError(), "epochs": 2, "batch": 16 } };
}

add("a model trains in the application's context as on the CPU, whatever state the application leaves between the steps", async ({ backend, options }) => {
    const gl = newCanvas().getContext(NAMES[backend]);
    const objects = appObjects(gl);
    const { samples, layers, "options": training } = readmeModel();
    const cpu = await gw.backend.addResource({ "backend": "js" });
    messUp(gl, objects);
    const resource = await gw.backend.addResource({ backend, "device": gl, options });
    try {
        const info = gw.backend.listResources().find((each) => each.id === resource);
        const renderer = gl.getExtension("WEBGL_debug_renderer_info");
        check(info.device === String(gl.getParameter(renderer ? renderer.UNMASKED_RENDERER_WEBGL : gl.RENDERER)), `the GPU is the context's: ${info.device}`);
        const reference = await trainOn(cpu, layers, samples, training);
        const trained = await trainOn(resource, layers, samples, { ...training, "between": () => messUp(gl, objects) });
        agree(trained.losses, reference.losses, "float64", 1e-4, "losses");
        agree([trained.evaluation], [reference.evaluation], "float64", 1e-4, "evaluation");
        agree(trained.predictions, reference.predictions, "float32", 1e-4, "predictions");
        check(trained.plan.nodes.some((node) => node.kernel.startsWith(`${backend}.`)), "the model ran on the GPU");
    } finally {
        await gw.backend.removeResource(resource);
        await gw.backend.removeResource(cpu);
    }
    check(stillDraws(gl, objects), "the context is the application's again, and draws");
    gl.getExtension("WEBGL_lose_context")?.loseContext();
});

// Predicts with a small model on `resource` and returns the prediction.
async function predictOn(resource) {
    const input = new gw.layers.Input({ "shape": [3] });
    const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.Ones() }).connect(input);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam()
    });
    const probe = new gw.data.Tensor([1, 2, 3], [1, 3]);
    const predicted = await model.predict(probe);
    const values = Array.from(await predicted.data());
    [probe, predicted].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return values;
}

add("a canvas lends the resource its context, or gets one that the application then draws with", async ({ backend, options }) => {
    const name = NAMES[backend];
    const lending = newCanvas();
    const gl = lending.getContext(name);
    const empty = typeof document === "object" ? document.createElement("canvas") : newCanvas();
    for (const [canvas, label] of [[lending, "a canvas with a context"], [empty, "a canvas without one"]]) {
        const resource = await gw.backend.addResource({ backend, "device": canvas, options });
        try {
            agree(await predictOn(resource), [6, 6], "float32", 1e-6, `${label}: the prediction`);
        } finally {
            await gw.backend.removeResource(resource);
        }
    }
    check(lending.getContext(name) === gl, "the canvas's context is the one it had");
    const opened = empty.getContext(name);
    check(opened !== null && !opened.isContextLost(), "the context opened on the canvas stays open after the resource is removed");
    for (const each of [gl, opened]) {
        each.getExtension("WEBGL_lose_context")?.loseContext();
    }
});

add("the device option takes the application's context of the backend's version, or its canvas", async ({ backend, options }) => {
    const other = backend === "webgl2" ? "webgl" : "webgl2";
    const wrong = newCanvas().getContext(other);
    if (wrong !== null) {
        await rejects(gw.backend.addResource({ backend, "device": wrong, options }), (error) => error instanceof TypeError && error.message.includes(`goes to the "${other}" backend`), "a context of the other version");
        check(!wrong.isContextLost(), "a context that was not taken stays open");
        wrong.getExtension("WEBGL_lose_context")?.loseContext();
    }
    const drawn = newCanvas();
    drawn.getContext("2d");
    await rejects(gw.backend.addResource({ backend, "device": drawn, options }), (error) => error instanceof TypeError && /has a context other than WebGL/.test(error.message), "a canvas with a 2d context");
    await rejects(gw.backend.addResource({ backend, "device": {}, options }), (error) => error instanceof TypeError && /the application's WebGL \d context or its canvas/.test(error.message), "an object of no kind");
    const gl = newCanvas().getContext(NAMES[backend]);
    await rejects(gw.backend.addResource({ "backend": "auto", "device": gl }), (error) => error instanceof TypeError && /decides the backend: name it/.test(error.message), "\"auto\"");
    gl.getExtension("WEBGL_lose_context")?.loseContext();
});
