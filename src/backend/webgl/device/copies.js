// The copies of a WebGL device (index.js copy()): all of a texture's values into another of as
// many, by a draw over the whole target; or a range of values into a range of another (stacking
// a batch), by a draw over the rows of the target that hold the range, which discards the texels
// outside it, so that they keep their values. The range's bounds are uniforms, so that one
// program copies any range between textures of two sizes.

import { copyRangeSource, copySource } from "../glsl/copies.js";
import { Glsl } from "../glsl/dialect.js";

export class Copies {
    // What shaders are written for (WebGlDevice.target).
    #target;
    // (source, inputs, label) -> a program's handle; (handle, inputs, outputs, options) -> draws.
    #program;
    #draw;
    // A key of the kind of copy and the textures' sizes -> its program's handle.
    #handles = new Map();

    constructor(target, program, draw) {
        this.#target = target;
        this.#program = program;
        this.#draw = draw;
    }

    // Copies `count` texels of `source`, from texel `from` on, into `target`, from texel `to` on.
    copy(source, target, count, from = 0, to = 0) {
        if (count === 0) {
            return;
        }
        if (from === 0 && to === 0 && count === target.count) {
            const handle = this.#handleOf(`all ${count} ${source.width} ${source.height}`, () => copySource(new Glsl(this.#target), count, source.width, source.height), `a copy of ${count} values`);
            this.#draw(handle, [source], [target]);
            return;
        }
        const handle = this.#handleOf(`range ${target.count} ${source.width} ${source.height}`,
            () => copyRangeSource(new Glsl(this.#target), target.count, source.width, source.height), `a copy of values into a texture of ${target.count}`);
        const first = Math.floor(to / target.width);
        const last = Math.floor((to + count - 1) / target.width);
        this.#draw(handle, [source], [target], {
            "uniforms": { "copyStart": to, "copyEnd": to + count, "copyShift": to - from },
            "rows": [first, last - first + 1]
        });
    }

    clear() {
        this.#handles.clear();
    }

    #handleOf(key, source, label) {
        let handle = this.#handles.get(key);
        if (handle === undefined) {
            handle = this.#program(source(), 1, label);
            this.#handles.set(key, handle);
        }
        return handle;
    }
}
