// Copies between a tensor's texture and the application's WebGLBuffer on "webgl2"
// (Tensor.fromBuffer(), toBuffer(); the plan: docs/plans/done/2026-12-03-webgl2-buffers.md). The values
// are 32-bit words, as the device's "words" texels hold them: float32, int32, uint32 and bool as
// they are, 4 bytes each. Into the texture through the pixel unpack buffer (texSubImage2D of
// RED_INTEGER words); into the buffer by transform feedback, which writes 4 bytes a value on any
// WebGL 2 GPU (reading a texture into a pixel pack buffer one value a texel needs RED_INTEGER
// reads, which a driver may not allow): a vertex shader reads each value, the rasterizer is off.

import { log2 } from "./textures.js";

// The vertex shader that gives word `gl_VertexID` of a texture `width` texels wide (a power of
// two) to transform feedback, and the fragment shader that a program needs beside it.
const vertexOf = (width) => [
    "#version 300 es",
    "uniform highp usampler2D input0;",
    "flat out highp uint word;",
    "void main() {",
    `    word = texelFetch(input0, ivec2(gl_VertexID & ${width - 1}, gl_VertexID >> ${log2(width)}), 0).r;`,
    "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);",
    "    gl_PointSize = 1.0;",
    "}"
].join("\n");
const FRAGMENT = "#version 300 es\nprecision highp float;\nout vec4 color;\nvoid main() {\n    color = vec4(0.0);\n}";

// True if `buffer` is a WebGLBuffer of `gl`; isBuffer() throws for what is not a WebGLBuffer.
function isBufferOf(gl, buffer) {
    try {
        return gl.isBuffer(buffer);
    } catch {
        return false;
    }
}

export class BufferCopies {
    #gl;
    // The device's work (WebGlDevice): uploads() and draws(units) set the state of the context
    // that uploads and draws rely on (state.js); requireAlive() throws ResourceLostError where
    // the device is lost or removed.
    #uploads;
    #draws;
    #requireAlive;
    #feedback = null;
    // A texture's width -> the program that reads its words for transform feedback.
    #programs = new Map();

    constructor(gl, { uploads, draws, requireAlive }) {
        this.#gl = gl;
        this.#uploads = uploads;
        this.#draws = draws;
        this.#requireAlive = requireAlive;
    }

    // Throws unless `buffer` is a WebGLBuffer of this context that holds `byteLength` bytes from
    // `offset` on, a multiple of 4. (A lost context knows none of its buffers: that is a
    // ResourceLostError.)
    require(buffer, byteLength, offset) {
        this.#requireAlive();
        const gl = this.#gl;
        if (!isBufferOf(gl, buffer)) {
            throw new TypeError("A tensor on \"webgl2\" is copied from and to a WebGLBuffer of its resource's context.");
        }
        gl.bindBuffer(gl.COPY_READ_BUFFER, buffer);
        const size = gl.getBufferParameter(gl.COPY_READ_BUFFER, gl.BUFFER_SIZE);
        gl.bindBuffer(gl.COPY_READ_BUFFER, null);
        if (!Number.isInteger(offset) || offset < 0 || offset % 4 !== 0 || offset + byteLength > size) {
            throw new RangeError(`${byteLength} bytes from offset ${offset} (a multiple of 4) do not fit a WebGLBuffer of ${size} bytes.`);
        }
    }

    // Copies `count` words of `buffer`, from byte `offset` on, into a tensor's texture `target`.
    from(buffer, target, count, offset) {
        this.#requireAlive();
        const gl = this.#gl;
        this.#uploads();
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, buffer);
        gl.bindTexture(gl.TEXTURE_2D, target.texture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        const { width } = target;
        const rows = Math.floor(count / width);
        if (rows > 0) {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, rows, gl.RED_INTEGER, gl.UNSIGNED_INT, offset);
        }
        if (count > rows * width) {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, count - rows * width, 1, gl.RED_INTEGER, gl.UNSIGNED_INT, offset + rows * width * 4);
        }
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    }

    // Copies `count` words of a tensor's texture `source` into `buffer`, from byte `offset` on,
    // by transform feedback.
    to(source, buffer, count, offset) {
        this.#requireAlive();
        const gl = this.#gl;
        this.#draws(1);
        // A draw needs a complete framebuffer, even with the rasterizer off: the canvas's is.
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.useProgram(this.#programOf(source.width));
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, source.texture);
        // A buffer that transform feedback writes may be bound nowhere else meanwhile.
        for (const target of [gl.ARRAY_BUFFER, gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, gl.PIXEL_PACK_BUFFER, gl.PIXEL_UNPACK_BUFFER, gl.UNIFORM_BUFFER]) {
            gl.bindBuffer(target, null);
        }
        this.#feedback ??= gl.createTransformFeedback();
        gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this.#feedback);
        gl.bindBufferRange(gl.TRANSFORM_FEEDBACK_BUFFER, 0, buffer, offset, count * 4);
        gl.enable(gl.RASTERIZER_DISCARD);
        gl.beginTransformFeedback(gl.POINTS);
        gl.drawArrays(gl.POINTS, 0, count);
        gl.endTransformFeedback();
        gl.disable(gl.RASTERIZER_DISCARD);
        gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
        gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    }

    clear() {
        const gl = this.#gl;
        this.#programs.forEach((program) => gl.deleteProgram(program));
        this.#programs.clear();
        gl.deleteTransformFeedback(this.#feedback);
        this.#feedback = null;
    }

    // The transform feedback program of a texture's width, linked once.
    #programOf(width) {
        let program = this.#programs.get(width);
        if (program === undefined) {
            const gl = this.#gl;
            program = gl.createProgram();
            for (const [type, source] of [[gl.VERTEX_SHADER, vertexOf(width)], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
                const shader = gl.createShader(type);
                gl.shaderSource(shader, source);
                gl.compileShader(shader);
                gl.attachShader(program, shader);
                gl.deleteShader(shader);
            }
            gl.transformFeedbackVaryings(program, ["word"], gl.SEPARATE_ATTRIBS);
            gl.linkProgram(program);
            if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
                throw new Error(`The transform feedback program of GradWeaver did not link: ${gl.getProgramInfoLog(program)}`);
            }
            gl.useProgram(program);
            gl.uniform1i(gl.getUniformLocation(program, "input0"), 0);
            this.#programs.set(width, program);
        }
        return program;
    }
}
