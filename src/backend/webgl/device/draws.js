// Drawing on a WebGL device: a program (programs.js) drawn into output textures, a pixel per value,
// with its input textures bound to texture units 0, 1, ... (its samplers input0, input1, ...). The
// outputs are attached to one framebuffer, several through draw buffers, and stay attached until
// the next draw: a texture that is deleted meanwhile is detached first (release()), since a
// context keeps a deleted texture's memory while a framebuffer that is not bound has it attached.

export class Draws {
    #gl;
    #version;
    // WebGL 1's WEBGL_draw_buffers, or null.
    #drawBuffers;
    #framebuffer;
    // The textures attached to the framebuffer now, as draw buffers (null: released since).
    #attached = [];

    constructor(gl, version, drawBuffers) {
        this.#gl = gl;
        this.#version = version;
        this.#drawBuffers = drawBuffers;
        this.#framebuffer = gl.createFramebuffer();
    }

    // Draws the current program into `outputs`, which hold the same number of values: all their
    // rows, or `rows`, [first, count] (gl_FragCoord stays the texture's own). An output
    // { canvas: true, width, height } is the context's canvas (its default framebuffer).
    draw(inputs, outputs, rows = null) {
        const gl = this.#gl;
        inputs.forEach((buffer, unit) => {
            gl.activeTexture(gl.TEXTURE0 + unit);
            gl.bindTexture(gl.TEXTURE_2D, buffer.texture);
        });
        if (outputs[0].canvas) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.viewport(0, 0, outputs[0].width, outputs[0].height);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            return;
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.#framebuffer);
        const attachments = outputs.map((_, k) => this.#attachment(k));
        outputs.forEach((buffer, k) => gl.framebufferTexture2D(gl.FRAMEBUFFER, attachments[k], gl.TEXTURE_2D, buffer.texture, 0));
        // An output of an earlier draw that stays attached could be an input of this one, and a
        // draw cannot read a texture that is attached (a feedback loop).
        for (let k = outputs.length; k < this.#attached.length; k++) {
            gl.framebufferTexture2D(gl.FRAMEBUFFER, this.#attachment(k), gl.TEXTURE_2D, null, 0);
        }
        if (outputs.length !== this.#attached.length) {
            if (this.#version === 2) {
                gl.drawBuffers(attachments);
            } else {
                this.#drawBuffers?.drawBuffersWEBGL(attachments);
            }
        }
        this.#attached = outputs.map((buffer) => buffer.texture);
        if (rows === null) {
            gl.viewport(0, 0, outputs[0].width, outputs[0].height);
        } else {
            gl.viewport(0, rows[0], outputs[0].width, rows[1]);
        }
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // Detaches a texture that the last draw left attached, before it is deleted or given back
    // to the application; the framebuffers bound stay the ones they were.
    release(texture) {
        const k = this.#attached.indexOf(texture);
        if (k === -1) {
            return;
        }
        const gl = this.#gl;
        const bound = (this.#version === 2 ? [gl.DRAW_FRAMEBUFFER, gl.READ_FRAMEBUFFER] : [gl.FRAMEBUFFER]).map((target) => [target, gl.getParameter(target === gl.READ_FRAMEBUFFER ? gl.READ_FRAMEBUFFER_BINDING : gl.FRAMEBUFFER_BINDING)]);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.#framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, this.#attachment(k), gl.TEXTURE_2D, null, 0);
        bound.forEach(([target, framebuffer]) => gl.bindFramebuffer(target, framebuffer));
        this.#attached[k] = null;
    }

    clear() {
        this.#gl.deleteFramebuffer(this.#framebuffer);
        this.#attached = [];
    }

    // The attachment point of output k.
    #attachment(k) {
        if (this.#version === 1 && this.#drawBuffers) {
            return this.#drawBuffers.COLOR_ATTACHMENT0_WEBGL + k;
        }
        return this.#gl.COLOR_ATTACHMENT0 + k;
    }
}
