// The state of a WebGL context that a device's work relies on, and its vertex array
// (docs/plans/done/2026-12-02-applications-own-devices.md). Draws need no blending, depth, stencil or
// scissor test, face culling, rasterizer discard or dithering (on by default in WebGL, and free
// to change the bytes a draw writes, which texels of bytes and 8-bit pixels must keep), every
// color channel written, no sampler
// object on the units they read (WebGL 2: its filtering would leave an integer texture incomplete),
// and a vertex array of the device's own: none of the application's attributes, which may point
// into short buffers (WebGL 2 draws with no attribute, WebGL 1 with attribute 0, the corners).
// Uploads and reads need no buffer bound for pixel transfers, where a typed array would be an
// offset, and the pixel store's defaults. In a context of its own nothing else changes them: the
// device sets them once (dithering off: the rest are a new context's defaults). In an application's context, which the application changes between the
// device's calls, it sets them before each draw, upload and read, and leaves its own objects
// bound: the application sets its state again before it draws (three.js: renderer.resetState()).

// The corners of the one triangle that covers a draw's output, (-1, -1), (3, -1) and (-1, 3), for
// GLSL ES 1.00, whose vertex shader reads them from attribute 0 (programs.js).
const CORNERS = new Float32Array([-1, -1, 3, -1, -1, 3]);

const CAPABILITIES = ["BLEND", "CULL_FACE", "DEPTH_TEST", "STENCIL_TEST", "SCISSOR_TEST", "DITHER"];

export class ContextState {
    #gl;
    #version;
    // True in an application's context.
    #shared;
    // OES_vertex_array_object on WebGL 1, or null; the vertex array, or null on WebGL 1 without it.
    #arrays = null;
    #array = null;
    // WebGL 1's buffer of the triangle's corners, read by attribute 0.
    #corners = null;
    #capabilities;
    // How many attributes the context has.
    #attributes;

    constructor(gl, version, extensions, shared) {
        this.#gl = gl;
        this.#version = version;
        this.#shared = shared;
        this.#capabilities = [...CAPABILITIES, ...(version === 2 ? ["RASTERIZER_DISCARD"] : [])].map((name) => gl[name]);
        this.#attributes = gl.getParameter(gl.MAX_VERTEX_ATTRIBS);
        gl.disable(gl.DITHER);
        if (version === 2) {
            this.#array = gl.createVertexArray();
            gl.bindVertexArray(this.#array);
            return;
        }
        this.#arrays = extensions.OES_vertex_array_object ?? null;
        this.#array = this.#arrays?.createVertexArrayOES() ?? null;
        this.#arrays?.bindVertexArrayOES(this.#array);
        this.#corners = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.#corners);
        gl.bufferData(gl.ARRAY_BUFFER, CORNERS, gl.STATIC_DRAW);
        this.#pointCorners();
    }

    // Before a draw that reads `units` texture units.
    draws(units) {
        if (!this.#shared) {
            return;
        }
        const gl = this.#gl;
        if (this.#version === 2) {
            gl.bindVertexArray(this.#array);
            for (let unit = 0; unit < units; unit++) {
                gl.bindSampler(unit, null);
            }
        } else if (this.#arrays !== null) {
            this.#arrays.bindVertexArrayOES(this.#array);
        } else {
            // The context's one set of attributes: the corners at 0, the application's off.
            for (let index = 1; index < this.#attributes; index++) {
                gl.disableVertexAttribArray(index);
            }
            gl.bindBuffer(gl.ARRAY_BUFFER, this.#corners);
            this.#pointCorners();
        }
        for (const capability of this.#capabilities) {
            gl.disable(capability);
        }
        gl.colorMask(true, true, true, true);
    }

    // Before values are written into a texture.
    uploads() {
        if (!this.#shared) {
            return;
        }
        const gl = this.#gl;
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        // An image decoded as the browser does on a canvas (the host's pixels), rows of any width.
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.BROWSER_DEFAULT_WEBGL);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        if (this.#version === 2) {
            gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
            for (const name of ["UNPACK_ROW_LENGTH", "UNPACK_SKIP_ROWS", "UNPACK_SKIP_PIXELS"]) {
                gl.pixelStorei(gl[name], 0);
            }
        }
    }

    // Before a texture is read.
    reads() {
        if (!this.#shared) {
            return;
        }
        const gl = this.#gl;
        gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
        if (this.#version === 2) {
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
            for (const name of ["PACK_ROW_LENGTH", "PACK_SKIP_ROWS", "PACK_SKIP_PIXELS"]) {
                gl.pixelStorei(gl[name], 0);
            }
        }
    }

    clear() {
        const gl = this.#gl;
        if (this.#version === 2) {
            gl.deleteVertexArray(this.#array);
        } else {
            this.#arrays?.deleteVertexArrayOES(this.#array);
            gl.deleteBuffer(this.#corners);
        }
    }

    // Attribute 0 reads the corners from the array buffer bound.
    #pointCorners() {
        const gl = this.#gl;
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    }
}
