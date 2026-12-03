// The programs of a WebGL device: a fragment shader per kernel (glsl/), with the one vertex shader
// that covers the output texture, compiled once per source. With KHR_parallel_shader_compile they
// compile side by side, and compiled() resolves when they are done, as WebGPU's pipelines do; a
// program that did not compile is reported when it is first used.

import { waitFor } from "./waiting.js";

// One triangle that covers the whole output: (-1, -1), (3, -1) and (-1, 3). GLSL ES 3.00 makes
// its corners from gl_VertexID; GLSL ES 1.00 reads them from a buffer (see WebGlDevice).
const VERTEX = {
    "2": "#version 300 es\nvoid main() {\n    vec2 corner = vec2(float((gl_VertexID & 1) << 2), float((gl_VertexID & 2) << 1));\n    gl_Position = vec4(corner - 1.0, 0.0, 1.0);\n}",
    "1": "attribute vec2 corner;\nvoid main() {\n    gl_Position = vec4(corner, 0.0, 1.0);\n}"
};

// The corners of the triangle, for GLSL ES 1.00, whose attribute `corner` is at location 0.
export const CORNERS = new Float32Array([-1, -1, 3, -1, -1, 3]);

// The time between two looks at whether programs have compiled, once a wait is long, in
// milliseconds (waiting.js).
const POLL = 1;

export class Programs {
    #gl;
    #version;
    // The KHR_parallel_shader_compile extension, or null.
    #parallel;
    #vertex;
    // source -> handle: { program, fragment, inputs, source, label, checked }
    #handles = new Map();
    // Handles whose programs may still be compiling.
    #pending = [];

    constructor(gl, version, parallel) {
        this.#gl = gl;
        this.#version = version;
        this.#parallel = parallel;
        this.#vertex = gl.createShader(gl.VERTEX_SHADER);
        gl.shaderSource(this.#vertex, VERTEX[version]);
        gl.compileShader(this.#vertex);
    }

    /**
     * The program of a fragment shader that reads `inputs` textures (samplers input0, input1, ...),
     * compiled once: a handle, usable once compiled() has resolved. `label` says what it draws (an
     * op, the shape of its result, the pass), for an error.
     */
    get(source, inputs, label = "a kernel") {
        let handle = this.#handles.get(source);
        if (handle === undefined) {
            const gl = this.#gl;
            const fragment = gl.createShader(gl.FRAGMENT_SHADER);
            gl.shaderSource(fragment, source);
            gl.compileShader(fragment);
            const program = gl.createProgram();
            gl.attachShader(program, this.#vertex);
            gl.attachShader(program, fragment);
            if (this.#version === 1) {
                gl.bindAttribLocation(program, 0, "corner");
            }
            gl.linkProgram(program);
            handle = { program, fragment, inputs, source, label, "checked": false };
            this.#handles.set(source, handle);
            this.#pending.push(handle);
        }
        return handle;
    }

    // Resolves once the programs asked for so far have compiled (or failed to).
    async compiled() {
        if (this.#parallel === null) {
            this.#pending = [];
            return;
        }
        const done = this.#parallel.COMPLETION_STATUS_KHR;
        await waitFor(() => {
            this.#pending = this.#pending.filter((handle) => this.#gl.isProgram(handle.program) && !this.#gl.getProgramParameter(handle.program, done));
            return this.#pending.length === 0;
        }, () => null, POLL);
    }

    // Makes a program the current one; the first time, checks that it linked and points its
    // samplers at texture units 0, 1, ...
    use(handle) {
        const gl = this.#gl;
        if (!handle.checked) {
            if (!gl.getProgramParameter(handle.program, gl.LINK_STATUS)) {
                const log = gl.getShaderInfoLog(handle.fragment) || gl.getProgramInfoLog(handle.program);
                throw new Error(`A WebGL shader of GradWeaver, of ${handle.label}, did not compile: ${log}\n${handle.source}`);
            }
            gl.useProgram(handle.program);
            for (let unit = 0; unit < handle.inputs; unit++) {
                const location = gl.getUniformLocation(handle.program, `input${unit}`);
                if (location !== null) {
                    gl.uniform1i(location, unit);
                }
            }
            handle.checked = true;
            return;
        }
        gl.useProgram(handle.program);
    }

    // Sets uniforms of the current program (`handle`, made current by use()): { name: value },
    // an int on WebGL 2, a float on WebGL 1, as the dialect declares indices.
    setUniforms(handle, values) {
        const gl = this.#gl;
        handle.locations ??= new Map();
        for (const [name, value] of Object.entries(values)) {
            if (!handle.locations.has(name)) {
                handle.locations.set(name, gl.getUniformLocation(handle.program, name));
            }
            const location = handle.locations.get(name);
            if (this.#version === 2) {
                gl.uniform1i(location, value);
            } else {
                gl.uniform1f(location, value);
            }
        }
    }

    clear() {
        const gl = this.#gl;
        for (const { program, fragment } of this.#handles.values()) {
            gl.deleteProgram(program);
            gl.deleteShader(fragment);
        }
        gl.deleteShader(this.#vertex);
        this.#handles.clear();
        this.#pending = [];
    }
}
