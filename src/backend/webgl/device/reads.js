// Reading values back from a WebGL device. A read takes the texture as it is when it is asked for
// (later draws may write into it again before the step submits), and resolves after the next
// submit(), as a WebGPU read does, to the values as the texels hold them (textures.js): words or
// floats. WebGL 2 copies the texture into a pixel buffer and sets a fence, so the page does not
// wait while the GPU works; the values are taken once the fence has passed. But a read that waits
// alone (nothing recorded in the task after its submit: a prediction, not a training step whose
// next step runs meanwhile) takes them at once, which waits for the GPU as WebGL 1's read does:
// browsers say a fence has passed late, Firefox some 5 ms after the work, Chrome 0.7 ms (a
// prediction of a one-unit model took 5.9 ms in Firefox and 0.33 in Chrome; the inference-speed
// plan). WebGL 1 has neither pixel buffers nor fences, and reads at once. A submit's draws are sent
// (send()) at once where it waits, or reads do; else a little later (flushes.js).

import { Flushes } from "./flushes.js";
import { readFormatOf, valuesOf } from "./textures.js";
import { nextTask } from "../../gpu/tasks.js";
import { waitFor } from "./waiting.js";

export class Reads {
    #gl;
    #version;
    #texels;
    #framebuffer;
    // How texels are read back (readFormatOf()), found with the first read: on WebGL 2, whether
    // the implementation reads one component is known once a texture is attached.
    #format = null;
    // Reads asked for since the last finish(): { count, size, pixels, sync, values, resolve,
    // reject }
    #pending = [];
    #flushes;

    constructor(gl, version, texels) {
        this.#gl = gl;
        this.#version = version;
        this.#texels = texels;
        this.#framebuffer = gl.createFramebuffer();
        this.#flushes = new Flushes(gl);
    }

    // A read of the first `count` values of a buffer, which resolves after finish().
    start(buffer, count) {
        const gl = this.#gl;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.#framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, buffer.texture, 0);
        const { width } = buffer;
        this.#format ??= readFormatOf(gl, this.#texels, this.#version === 2 && gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_FORMAT) === gl.RED_INTEGER && gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_TYPE) === gl.UNSIGNED_INT);
        const { format, type, array, components } = this.#format;
        // Whole rows, as few as hold the values.
        const rows = Math.ceil(count / width);
        const read = { count, "size": width * rows * components };
        if (this.#version === 2) {
            read.pixels = gl.createBuffer();
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, read.pixels);
            gl.bufferData(gl.PIXEL_PACK_BUFFER, read.size * array.BYTES_PER_ELEMENT, gl.STREAM_READ);
            gl.readPixels(0, 0, width, rows, format, type, 0);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
            read.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        } else {
            const pixels = new array(read.size);
            gl.readPixels(0, 0, width, rows, format, type, pixels);
            read.values = valuesOf(pixels, components, count);
        }
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
        return new Promise((resolve, reject) => {
            this.#pending.push({ ...read, resolve, reject });
        });
    }

    // Resolves the reads asked for so far, once the GPU has done the work they wait for. `alive()`
    // tells whether to keep waiting, and `lost()` gives the error of a device that is not, with
    // which the reads and this reject; `recorded()` counts the device's work, and where it has
    // not changed in the task after this was called, the reads wait alone and are taken at once.
    async finish(alive, lost, recorded = () => 0) {
        const reads = this.#pending;
        this.#pending = [];
        try {
            let alone = false;
            if (reads.some((read) => read.sync)) {
                const before = recorded();
                await nextTask();
                alone = recorded() === before;
            }
            for (const read of reads) {
                if (read.sync) {
                    if (!alive()) {
                        throw lost();
                    }
                    if (!alone) {
                        await this.#passed(read.sync, alive, lost);
                    }
                    read.values = this.#take(read);
                }
                read.resolve(read.values);
            }
        } catch (error) {
            reads.forEach((read) => read.reject(error));
            throw error;
        } finally {
            reads.forEach((read) => this.#release(read));
        }
    }

    // The reads asked for and not finished.
    get waiting() {
        return this.#pending.length;
    }

    // At a submit: sends the draws made so far, at once where the submit waits (`wait`) or reads
    // do, and says whether it waits; else a little later (flushes.js).
    send(wait) {
        if (!wait && this.#pending.length === 0) {
            this.#flushes.later();
            return false;
        }
        this.#flushes.now();
        return true;
    }

    // Where `failure` is an error (the context's), rejects the reads asked for with it, and throws it.
    check(failure) {
        if (failure !== null) {
            this.fail(failure);
            throw failure;
        }
    }

    // Rejects the reads asked for and not finished.
    fail(error) {
        const reads = this.#pending;
        this.#pending = [];
        reads.forEach((read) => {
            this.#release(read);
            read.reject(error);
        });
    }

    // Rejects the reads asked for with `error`: the device is gone.
    clear(error) {
        this.fail(error);
        this.#gl.deleteFramebuffer(this.#framebuffer);
    }

    // The values of a WebGL 2 read whose fence has passed.
    #take(read) {
        const gl = this.#gl;
        const { array, components } = this.#format;
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, read.pixels);
        const pixels = new array(read.size);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, pixels);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        return valuesOf(pixels, components, read.count);
    }

    // Resolves once a fence has passed; rejects if the device is lost meanwhile (`lost()`), or
    // the wait fails on one that is not.
    async #passed(sync, alive, lost) {
        const gl = this.#gl;
        let status = null;
        await waitFor(() => {
            status = gl.clientWaitSync(sync, 0, 0);
            return status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED;
        }, () => {
            if (!alive()) {
                return lost();
            }
            return status === gl.WAIT_FAILED ? new Error("WebGL could not wait for a read's work.") : null;
        });
    }

    #release(read) {
        if (read.sync) {
            this.#gl.deleteSync(read.sync);
            read.sync = null;
        }
        if (read.pixels) {
            this.#gl.deleteBuffer(read.pixels);
            read.pixels = null;
        }
    }
}
