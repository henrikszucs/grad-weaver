// The copies of a WebGL device (index.js copy()): all of a texture's values into another of as
// many, by a draw over the whole target; or a range of values into a range of another (stacking
// a batch), by a draw over the rows of the target that hold the range, which discards the texels
// outside it, so that they keep their values. What the shaders do not depend on are uniforms: one
// program copies any texture into one as wide (a variable into its staging or a plan's memory),
// and one any range from a texture of a size.

import { Glsl } from "../glsl/dialect.js";
import { copyAlikeSource, copyRangeSource, copySource } from "../shaders/copies.js";

export class Copies {
    // What shaders are written for (WebGlDevice.target).
    #target;
    // The device's work (WebGlDevice): program(source, inputs, label) -> a program's handle;
    // draw(handle, inputs, outputs, options).
    #program;
    #draw;
    // A key of the kind of copy and the sizes its shader has -> its program's handle.
    #handles = new Map();

    constructor(target, { program, draw }) {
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
            if (source.width === target.width) {
                const handle = this.#handleOf("alike", () => copyAlikeSource(new Glsl(this.#target)), "a copy of a texture");
                const uniforms = { "copyWidth": target.width, "copyCount": count, ...(this.#target.version === 1 ? { "copyHeight": source.height } : {}) };
                this.#draw(handle, [source], [target], { uniforms });
                return;
            }
            const handle = this.#handleOf(`all ${count} ${source.width} ${source.height}`, () => copySource(new Glsl(this.#target), count, source.width, source.height), `a copy of ${count} values`);
            this.#draw(handle, [source], [target]);
            return;
        }
        const handle = this.#handleOf(`range ${source.width} ${source.height}`,
            () => copyRangeSource(new Glsl(this.#target), source.width, source.height), "a copy of a range of values");
        const first = Math.floor(to / target.width);
        const last = Math.floor((to + count - 1) / target.width);
        this.#draw(handle, [source], [target], {
            "uniforms": { "copyWidth": target.width, "copyStart": to, "copyEnd": to + count, "copyShift": to - from },
            "rows": [first, last - first + 1]
        });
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
