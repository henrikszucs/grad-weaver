// The programs of a WebGL device: a fragment shader per kernel (glsl/), with the one vertex shader
// that covers the output texture, compiled once per source. With KHR_parallel_shader_compile they
// compile side by side, and compiled() resolves when they are done, as WebGPU's pipelines do; a
// program that did not compile is reported when it is first used. Shapes are constants of a
// shader, so each batch size and each model has programs of its own: a device keeps the ones
// used most recently, up to a limit, and compiles a released one again where it is used again.

import { waitFor } from "./waiting.js";

// One triangle that covers the whole output: (-1, -1), (3, -1) and (-1, 3). GLSL ES 3.00 makes
// its corners from gl_VertexID; GLSL ES 1.00 reads them from a buffer (state.js).
const VERTEX = {
    "2": "#version 300 es\nvoid main() {\n    vec2 corner = vec2(float((gl_VertexID & 1) << 2), float((gl_VertexID & 2) << 1));\n    gl_Position = vec4(corner - 1.0, 0.0, 1.0);\n}",
    "1": "attribute vec2 corner;\nvoid main() {\n    gl_Position = vec4(corner, 0.0, 1.0);\n}"
};

// The time between two looks at whether programs have compiled, once a wait is long, in
// milliseconds (waiting.js).
const POLL = 1;

// The most programs a device keeps (as WebGPU's pipelines: webgpu/device/pipelines.js): a prepared
// plan of the benchmarks' models has 30 to 100. Past it, the least recently used are released,
// down to this share of it, so that not every new program releases one.
export const PROGRAM_LIMIT = 512;
const KEPT = 0.75;

export class Programs {
    #gl;
    #lostError;
    #version;
    // The KHR_parallel_shader_compile extension, or null.
    #parallel;
    #vertex;
    #limit;
    // source -> handle: { program, fragment, inputs, source, label, checked, locations, used },
    // of the programs kept. A released handle has no program, and is not here.
    #handles = new Map();
    // Handles whose programs may still be compiling.
    #pending = [];
    // Counts the uses: a handle's `used` is the count at its last one.
    #clock = 0;

    // `lostError()`: the error of the device's lost context, which a program that did not compile
    // on a lost context is reported as.
    constructor(gl, version, parallel, limit = PROGRAM_LIMIT, lostError = () => new Error("The WebGL context was lost.")) {
        this.#gl = gl;
        this.#lostError = lostError;
        this.#version = version;
        this.#parallel = parallel;
        this.#limit = limit;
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
        const handle = this.#handles.get(source) ?? { "program": null, "fragment": null, inputs, source, label, "checked": false, "locations": null, "used": 0 };
        handle.used = ++this.#clock;
        if (handle.program === null) {
            this.#start(handle);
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
    // samplers at texture units 0, 1, ... A released one is compiled again first, at once.
    use(handle) {
        const gl = this.#gl;
        handle.used = ++this.#clock;
        if (handle.program === null) {
            this.#revive(handle);
        }
        if (!handle.checked) {
            if (!gl.getProgramParameter(handle.program, gl.LINK_STATUS)) {
                if (gl.isContextLost()) {
                    throw this.#lostError();
                }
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
        [...this.#handles.values()].forEach((handle) => this.#release(handle));
        this.#gl.deleteShader(this.#vertex);
        this.#pending = [];
    }

    // Compiles and links a handle's program, in the background where the context can, and keeps
    // it; then releases the least recently used ones past the limit.
    #start(handle) {
        const gl = this.#gl;
        const fragment = gl.createShader(gl.FRAGMENT_SHADER);
        gl.shaderSource(fragment, handle.source);
        gl.compileShader(fragment);
        const program = gl.createProgram();
        gl.attachShader(program, this.#vertex);
        gl.attachShader(program, fragment);
        if (this.#version === 1) {
            gl.bindAttribLocation(program, 0, "corner");
        }
        gl.linkProgram(program);
        Object.assign(handle, { program, fragment, "checked": false, "locations": null });
        this.#handles.set(handle.source, handle);
        this.#pending.push(handle);
        if (this.#handles.size > this.#limit) {
            const byUse = [...this.#handles.values()].sort((a, b) => a.used - b.used);
            byUse.slice(0, this.#handles.size - Math.max(1, Math.floor(this.#limit * KEPT))).forEach((old) => this.#release(old));
        }
    }

    // Gives a released handle its program again: compiled again, or taken over from the handle
    // that its source got meanwhile (another plan asked for it), so that a source has one program.
    #revive(handle) {
        const kept = this.#handles.get(handle.source);
        if (kept === undefined) {
            this.#start(handle);
            return;
        }
        const { program, fragment, checked, locations } = kept;
        Object.assign(handle, { program, fragment, checked, locations });
        Object.assign(kept, { "program": null, "fragment": null, "checked": false, "locations": null });
        this.#handles.set(handle.source, handle);
        this.#pending = this.#pending.map((each) => (each === kept ? handle : each));
    }

    // Deletes a handle's program and forgets it: whoever still holds the handle compiles it again
    // by using it.
    #release(handle) {
        this.#gl.deleteProgram(handle.program);
        this.#gl.deleteShader(handle.fragment);
        Object.assign(handle, { "program": null, "fragment": null, "checked": false, "locations": null });
        this.#handles.delete(handle.source);
    }
}
