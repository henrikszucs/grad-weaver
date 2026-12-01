// Reading values back from a WebGL device. A read takes the texture as it is when it is asked for
// (later draws may write into it again before the step submits), and resolves after the next
// submit(), as a WebGPU read does, to the values as the texels hold them (textures.js): words or
// floats. WebGL 2 copies the texture into a pixel buffer and sets a fence, so the page does not
// wait while the GPU works; the values are taken once the fence has passed. WebGL 1 has neither,
// and reads at once.

import { readFormatOf, valuesOf } from "./textures.js";

// The time between two looks at whether a fence has passed, in milliseconds.
const POLL = 1;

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

    constructor(gl, version, texels) {
        this.#gl = gl;
        this.#version = version;
        this.#texels = texels;
        this.#framebuffer = gl.createFramebuffer();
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
    // tells whether to keep waiting.
    async finish(alive) {
        const reads = this.#pending;
        this.#pending = [];
        try {
            for (const read of reads) {
                if (read.sync) {
                    await this.#passed(read.sync, alive);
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

    // Rejects the reads asked for and not finished.
    fail(error) {
        const reads = this.#pending;
        this.#pending = [];
        reads.forEach((read) => {
            this.#release(read);
            read.reject(error);
        });
    }

    clear() {
        this.fail(new Error("The device was destroyed."));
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

    // Resolves once a fence has passed; rejects if the device is lost meanwhile.
    async #passed(sync, alive) {
        const gl = this.#gl;
        for (;;) {
            const status = gl.clientWaitSync(sync, 0, 0);
            if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
                return;
            }
            if (status === gl.WAIT_FAILED || !alive()) {
                throw new Error("The WebGL context stopped while a read waited for it.");
            }
            await new Promise((resolve) => setTimeout(resolve, POLL));
        }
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
