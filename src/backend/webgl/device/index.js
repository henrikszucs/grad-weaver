// The device of the "webgl2" and "webgl" backends: one WebGL context, whose buffers are textures
// (textures.js) of 32-bit words ("webgl2") or floats ("webgl"). A kernel is a draw of a fragment
// shader into its output textures, a pixel per result element (programs.js, draws.js). Draws run
// in the order they are made; submit() checks the context for errors and resolves the reads asked
// for since the last one (reads.js). A draw cannot read the texture it writes, so the device
// makes no assignment in place (`inPlace`). The context is the device's own, or the application's
// (the `device` option), whose state it sets before its work (state.js) and which it leaves open.
// Its textures are kept by allocations.js.

import { getDType } from "../../../core/dtype/index.js";
import { OutOfMemoryError, ResourceLostError } from "../../../errors.js";
import { closeContext, onContextLost } from "../context.js";
import { computeDTypeOf, fromTexels, layoutOf, toTexels } from "../dtypes.js";
import { holdsIndicesFor } from "../indices.js";
import { Allocations } from "./allocations.js";
import { BufferCopies } from "./buffer-copies.js";
import { Copies } from "./copies.js";
import { Draws } from "./draws.js";
import { Pixels } from "./pixels.js";
import { Programs } from "./programs.js";
import { Reads } from "./reads.js";
import { shareScratch } from "./scratch.js";
import { ContextState } from "./state.js";
import { bytesPerValue, texelData, uploadTexels } from "./textures.js";

export class WebGlDevice {
    // Buffers are textures, not ArrayBuffers: the executable moves values in and out.
    hostMemory = false;
    inPlace = false;
    // The dtypes the device calculates in itself (dtypes.js): others it holds widened, or not.
    dtypes;
    features;
    // The GPU's name, as its renderer gives it (gw.backend.listResources()).
    name;
    // Images into tensors and tensors into textures and the canvas (pixels.js).
    pixels;
    // On WebGL 2, tensors from and to the application's buffers (buffer-copies.js), else null.
    bufferCopies;
    // What shaders are written for: { version, texels (textures.js), maxTextureSize, maxDrawBuffers }.
    target;
    #resource;
    #context;
    #gl;
    // The textures allocated, with their bytes (allocations.js).
    #buffers;
    #destroyed = false;
    #lost = null;
    #programs;
    #draws;
    #reads;
    #state;
    #copies;
    #unlisten;
    // A count of the work recorded (writes, reads, copies, draws): a read that nothing was
    // recorded after waits alone (reads.js finish()).
    #recorded = 0;

    // `drawBuffers`: the most outputs a draw writes, at most what the context can; `texels`: what
    // a texel holds (textures.js); `programLimit`: the most programs kept (programs.js; for tests).
    constructor(resource, context, { drawBuffers = Infinity, texels = context.version === 2 ? "words" : "floats", programLimit } = {}) {
        this.#resource = resource;
        this.#context = context;
        const { gl, version, limits, extensions } = context;
        this.#gl = gl;
        this.dtypes = Object.freeze(version === 2 ? ["float32", "int32", "uint32", "bool"] : ["float32"]);
        this.features = new Set(Object.keys(extensions));
        this.name = context.renderer;
        this.target = Object.freeze({ version, texels, "maxTextureSize": limits.maxTextureSize, "maxDrawBuffers": Math.min(limits.maxDrawBuffers, drawBuffers) });
        this.#programs = new Programs(gl, version, extensions.KHR_parallel_shader_compile ?? null, programLimit);
        this.#reads = new Reads(gl, version, texels);
        this.#draws = new Draws(gl, version, extensions.WEBGL_draw_buffers ?? null);
        this.#state = new ContextState(gl, version, extensions, !context.own);
        const detach = (texture) => this.#draws.release(texture);
        this.#buffers = new Allocations(gl, this.target, resource, detach);
        // What the copies, the pixels and the buffer copies do through the device.
        const work = {
            "program": (source, inputs, label) => this.program(source, inputs, label),
            "draw": (handle, inputs, outputs, options) => this.draw(handle, inputs, outputs, options),
            "uploads": () => this.#state.uploads(),
            "draws": (units) => this.#state.draws(units),
            detach,
            "requireAlive": () => this.#requireAlive()
        };
        this.#copies = new Copies(this.target, work);
        this.pixels = new Pixels(gl, this.target, context.canvas ?? null, work);
        this.bufferCopies = version === 2 ? new BufferCopies(gl, work) : null;
        this.#unlisten = onContextLost(context, () => (this.#lost = "the WebGL context was lost"));
    }

    // False once the resource was removed or the context was lost.
    get alive() {
        return !this.#destroyed && this.#lost === null && !this.#gl.isContextLost();
    }

    // The most textures one draw reads: fused groups are split to fit.
    get maxBindings() {
        return this.#context.limits.maxTextureUnits;
    }

    // True if the device holds every value of the dtype (dtypes.js); the others run on the host,
    // but for int32 on "webgl", which it holds as indices.
    canStore(dtype) {
        const found = layoutOf(dtype, this.target.version);
        return found !== null && !found.indices;
    }

    // True if the device holds every value of an instruction of a program for it: of the dtypes
    // it stores, and on "webgl" int32 where the result is exact from them as held (indices.js).
    holdsFor(instruction, program) {
        return this.target.version === 1 && holdsIndicesFor(instruction, program, (dtype) => this.canStore(dtype));
    }

    // The dtype a texel holds a dtype's values in (as a word or a float32 value).
    storageDType(dtype) {
        return computeDTypeOf(dtype, this.target.version);
    }

    // Bytes that `count` values take on this device: a texel each, whatever the dtype.
    byteLength(dtype, count) {
        return count * bytesPerValue(this.target.texels);
    }

    // A texture of byteLength / byteLength(dtype, 1) values, or of scratch memory in `layout`.
    allocate(byteLength, layout = {}) {
        this.#requireAlive();
        return this.#buffers.allocate(byteLength, layout);
    }

    // The scratch memory of a plan's kernels, shared among them (scratch.js): `requests`
    // [{ byteLength, layout }], layout as allocate() takes it or { parts: [...] } for several.
    allocateScratch(requests) {
        return shareScratch(requests, this.target, (byteLength, layout) => this.allocate(byteLength, layout));
    }

    // The bytes a buffer of this device takes, as allocate() made it (a tensor's, for a cache).
    allocatedBytes(buffer) {
        return this.#buffers.bytesOf(buffer);
    }

    free(buffer) {
        this.#buffers.free(buffer);
    }

    // Writes host values of a dtype (its typed array) into a buffer, before the draws made later.
    write(buffer, values, dtype) {
        this.#requireAlive();
        if (values.length > 0) {
            this.#recorded += 1;
            const { texels } = this.target;
            this.#state.uploads();
            uploadTexels(this.#gl, texels, buffer, texelData(toTexels(values, dtype, texels), texels), values.length);
        }
    }

    // The first `count` values of a buffer as they are now, in the dtype's typed array, after the
    // next submit(); a failed submit's error, marked handled (see webgpu/device/reads.js start()).
    read(buffer, dtype, count) {
        this.#requireAlive();
        if (count === 0) {
            return Promise.resolve(new (getDType(dtype).array)(0));
        }
        this.#state.reads();
        this.#recorded += 1;
        const values = this.#reads.start(buffer, count).then((texels) => fromTexels(texels, dtype, this.target.texels));
        values.catch(() => {});
        return values;
    }

    // Copies byteLength's worth of values of one buffer into another, from `sourceOffset` and
    // into `targetOffset` (bytes, whole values), texel by texel, by a draw (copies.js).
    copy(source, target, byteLength, sourceOffset = 0, targetOffset = 0) {
        const bytes = bytesPerValue(this.target.texels);
        this.#recorded += 1;
        this.#copies.copy(source, target, Math.ceil(byteLength / bytes), sourceOffset / bytes, targetOffset / bytes);
    }

    // The program of a fragment shader that reads `inputs` textures (programs.js): a handle,
    // usable once compiled() has resolved. `label` says what it draws, for an error.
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
        this.#recorded += 1;
        this.#draws.draw(inputs, outputs, rows);
    }

    /**
     * Sends the work drawn so far. Resolves when every read asked for has its values; rejects
     * with an error the context reported for the work, or ResourceLostError, and the reads asked
     * for reject with the same error.
     */
    async submit() {
        try {
            this.#requireAlive();
        } catch (error) {
            this.#reads.fail(error);
            throw error;
        }
        const gl = this.#gl;
        gl.flush();
        const status = gl.getError();
        const allocated = this.#buffers.takeAllocated();
        if (status !== gl.NO_ERROR) {
            const failure = status === gl.OUT_OF_MEMORY
                ? new OutOfMemoryError(this.#resource, allocated)
                : new Error(`WebGL reported error 0x${status.toString(16)} for work of resource "${this.#resource}"${this.#context.own ? "" : ", in the application's context: the error may be the application's"}.`);
            this.#reads.fail(failure);
            throw failure;
        }
        await this.#reads.finish(() => this.alive, () => this.#lostError(), () => this.#recorded);
    }

    destroy() {
        if (this.#destroyed) {
            return;
        }
        this.#destroyed = true;
        this.#unlisten();
        this.#buffers.freeAll();
        this.#reads.clear(this.#lostError());
        this.#programs.clear();
        this.#draws.clear();
        this.bufferCopies?.clear();
        this.#state.clear();
        if (this.#context.own) {
            closeContext(this.#gl);
        }
    }

    #requireAlive() {
        if (!this.alive) {
            throw this.#lostError();
        }
    }

    #lostError() {
        return new ResourceLostError(this.#resource, this.#destroyed ? "it was removed" : (this.#lost ?? "the WebGL context was lost"));
    }
}
