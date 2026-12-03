// The device of the "webgl2" and "webgl" backends: one WebGL context, whose buffers are textures
// (textures.js) of 32-bit words ("webgl2") or floats ("webgl"). A kernel is a draw of a fragment
// shader into its output textures, a pixel per result element (programs.js, draws.js). Draws run
// in the order they are made; submit() checks the context for errors and resolves the reads asked
// for since the last one (reads.js). A draw cannot read the texture it writes, so the device
// makes no assignment in place (`inPlace`). The context is the device's own, or the application's
// (the `device` option), whose state it sets before its work (state.js) and which it leaves open.

import { getDType } from "../../../core/dtype/index.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../../errors.js";
import { closeContext, onContextLost } from "../context.js";
import { computeDTypeOf, fromTexels, layoutOf, toTexels } from "../dtypes.js";
import { BufferCopies } from "./buffer-copies.js";
import { Copies } from "./copies.js";
import { Draws } from "./draws.js";
import { Pixels } from "./pixels.js";
import { Programs } from "./programs.js";
import { Reads } from "./reads.js";
import { shareScratch } from "./scratch.js";
import { ContextState } from "./state.js";
import { bytesPerValue, createTexture, texelData, textureLayout, uploadTexels } from "./textures.js";

// GLSL ES 1.00 holds indices in floats, exact below 2^24: no tensor of "webgl" is larger.
const LARGEST_WEBGL1 = 2 ** 24;

export class WebGlDevice {
    // Buffers are textures, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    inPlace = false;
    // The dtypes the device calculates in itself (dtypes.js): it holds others widened, and the
    // rest run on the host.
    dtypes;
    features;
    // The GPU's name, as the context's renderer gives it (gw.backend.listResources()).
    name;
    // Images into tensors and tensors into textures and the canvas (pixels.js); on WebGL 2,
    // tensors from and to the application's buffers (buffer-copies.js), else null.
    pixels;
    bufferCopies;
    // What shaders are written for: { version, texels, maxTextureSize, maxDrawBuffers }, `texels`
    // what a texel holds (textures.js).
    target;
    #resource;
    #context;
    #gl;
    // buffer -> the bytes it takes, for gw.memory()
    #buffers = new Map();
    // Bytes allocated since the last submit, which an error there says could not be.
    #allocated = 0;
    #destroyed = false;
    #lost = null;
    #programs;
    #draws;
    #reads;
    #state;
    #copies;

    // `drawBuffers`: the most outputs a draw writes, at most what the context can; `texels`: what
    // a texel holds, "words" on WebGL 2, "floats" or "bytes" on WebGL 1 (textures.js).
    constructor(resource, context, { drawBuffers = Infinity, texels = context.version === 2 ? "words" : "floats" } = {}) {
        this.#resource = resource;
        this.#context = context;
        const gl = context.gl;
        this.#gl = gl;
        const { version, limits, extensions } = context;
        this.dtypes = Object.freeze(version === 2 ? ["float32", "int32", "uint32", "bool"] : ["float32"]);
        this.features = new Set(Object.keys(extensions));
        this.name = context.renderer;
        this.target = Object.freeze({ version, texels, "maxTextureSize": limits.maxTextureSize, "maxDrawBuffers": Math.min(limits.maxDrawBuffers, drawBuffers) });
        this.#programs = new Programs(gl, version, extensions.KHR_parallel_shader_compile ?? null);
        this.#reads = new Reads(gl, version, texels);
        this.#draws = new Draws(gl, version, extensions.WEBGL_draw_buffers ?? null);
        this.#state = new ContextState(gl, version, extensions, !context.own);
        this.#copies = new Copies(this.target, (source, inputs, label) => this.program(source, inputs, label), (...draw) => this.draw(...draw));
        this.pixels = new Pixels(gl, this.target, context.canvas ?? null, { "program": (...made) => this.program(...made), "draw": (...draw) => this.draw(...draw), "uploads": () => this.#state.uploads() });
        this.bufferCopies = version === 2 ? new BufferCopies(gl, this.#state) : null;
        onContextLost(context, () => {
            this.#lost = this.#destroyed ? null : "the WebGL context was lost";
        });
    }

    // False once the resource was removed or the context was lost.
    get alive() {
        return !this.#destroyed && this.#lost === null && !this.#gl.isContextLost();
    }

    // The most textures one draw reads: fused groups are split to fit.
    get maxBindings() {
        return this.#context.limits.maxTextureUnits;
    }

    // True if the device holds the dtype (dtypes.js); the others run on the host.
    canStore(dtype) {
        return layoutOf(dtype, this.target.version) !== null;
    }

    // The dtype a texel holds a dtype's values in (as a word or a float32 value).
    storageDType(dtype) {
        return computeDTypeOf(dtype, this.target.version);
    }

    // Bytes that `count` values take on this device: a texel each, whatever the dtype.
    byteLength(dtype, count) {
        return count * bytesPerValue(this.target.texels);
    }

    // A texture of byteLength / byteLength(dtype, 1) values (see textures.js). `layout`:
    // { packed: true } for a kernel's scratch memory of four values per texel (on
    // "webgl2" RGBA32UI; WebGL 1's float textures hold four already), `count` then its texels.
    allocate(byteLength, layout = {}) {
        this.#requireAlive();
        const { version, maxTextureSize } = this.target;
        const texels = layout.packed && this.target.texels === "words" ? "words4" : this.target.texels;
        const count = Math.ceil(byteLength / bytesPerValue(texels));
        const { width, height } = textureLayout(count, maxTextureSize);
        if (height > maxTextureSize || (version === 1 && count > LARGEST_WEBGL1)) {
            throw new OutOfMemoryError(this.#resource, byteLength);
        }
        const buffer = { "texture": createTexture(this.#gl, texels, width, height), width, height, count };
        const bytes = width * height * bytesPerValue(texels);
        this.#buffers.set(buffer, bytes);
        this.#allocated += bytes;
        trackBytes(this.#resource, bytes);
        return buffer;
    }

    // The scratch memory of a plan's kernels, shared among them (scratch.js): `requests`
    // [{ byteLength, layout }], layout as allocate() takes it or { parts: [...] } for several.
    allocateScratch(requests) {
        return shareScratch(requests, this.target, (byteLength, layout) => this.allocate(byteLength, layout));
    }

    free(buffer) {
        const bytes = this.#buffers.get(buffer);
        if (bytes !== undefined) {
            this.#buffers.delete(buffer);
            untrackBytes(this.#resource, bytes);
            this.#gl.deleteTexture(buffer.texture);
        }
    }

    // Writes host values of a dtype (its typed array) into a buffer, before the draws made after
    // this.
    write(buffer, values, dtype) {
        this.#requireAlive();
        if (values.length > 0) {
            const { texels } = this.target;
            this.#state.uploads();
            uploadTexels(this.#gl, texels, buffer, texelData(toTexels(values, dtype, texels), texels), values.length);
        }
    }

    // The first `count` values of a buffer as they are now, in the dtype's typed array, after the
    // next submit().
    read(buffer, dtype, count) {
        this.#requireAlive();
        if (count === 0) {
            return Promise.resolve(new (getDType(dtype).array)(0));
        }
        this.#state.reads();
        return this.#reads.start(buffer, count).then((values) => fromTexels(values, dtype, this.target.texels));
    }

    // Copies byteLength's worth of values of one buffer into another, from `sourceOffset` and
    // into `targetOffset` (bytes, whole values), texel by texel, by a draw (copies.js).
    copy(source, target, byteLength, sourceOffset = 0, targetOffset = 0) {
        const bytes = bytesPerValue(this.target.texels);
        this.#copies.copy(source, target, Math.ceil(byteLength / bytes), sourceOffset / bytes, targetOffset / bytes);
    }

    // The program of a fragment shader that reads `inputs` textures, compiled once per device, in
    // the background where the context can: usable once compiled() has resolved. `label` says
    // what it draws, for an error (programs.js).
    program(source, inputs, label) {
        this.#requireAlive();
        return this.#programs.get(source, inputs, label);
    }

    compiled() {
        return this.#programs.compiled();
    }

    // Draws a program (a handle from program()) into `outputs`, which hold the same number of
    // values, with `inputs` bound to its samplers in order; `uniforms` ({ name: value }) and
    // `rows` ([first, count], the rows of the outputs drawn) where the program has them.
    draw(handle, inputs, outputs, { uniforms = null, rows = null } = {}) {
        this.#requireAlive();
        this.#programs.use(handle);
        if (uniforms !== null) {
            this.#programs.setUniforms(handle, uniforms);
        }
        this.#state.draws(inputs.length);
        this.#draws.draw(inputs, outputs, rows);
    }

    /**
     * Sends the work drawn so far. Resolves when every read asked for has its values; rejects
     * with an error the context reported for the work, or ResourceLostError.
     */
    async submit() {
        this.#requireAlive();
        const gl = this.#gl;
        gl.flush();
        const status = gl.getError();
        const allocated = this.#allocated;
        this.#allocated = 0;
        if (status !== gl.NO_ERROR) {
            const failure = status === gl.OUT_OF_MEMORY
                ? new OutOfMemoryError(this.#resource, allocated)
                : new Error(`WebGL reported error 0x${status.toString(16)} for work of resource "${this.#resource}"${this.#context.own ? "" : ", in the application's context: the error may be the application's"}.`);
            this.#reads.fail(failure);
            throw failure;
        }
        try {
            await this.#reads.finish(() => this.alive);
        } catch (error) {
            throw this.alive ? error : new ResourceLostError(this.#resource, this.#lost ?? "it was removed");
        }
    }

    destroy() {
        if (this.#destroyed) {
            return;
        }
        this.#destroyed = true;
        for (const buffer of [...this.#buffers.keys()]) {
            this.free(buffer);
        }
        this.#reads.clear();
        this.#programs.clear();
        this.#draws.clear();
        this.#copies.clear();
        this.bufferCopies?.clear();
        this.#state.clear();
        if (this.#context.own) {
            closeContext(this.#gl);
        }
    }

    #requireAlive() {
        if (this.#destroyed) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
        if (this.#lost !== null || this.#gl.isContextLost()) {
            throw new ResourceLostError(this.#resource, this.#lost ?? "the WebGL context was lost");
        }
    }
}
