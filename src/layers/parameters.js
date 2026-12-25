// Layers of one trained parameter, which PyTorch's models hold at a key of no module of its own:
// LayerScale, a factor per channel (torchvision's ConvNeXt, timm's LayerScale), and ClassToken, a
// vector put before each sample's steps (a vision transformer's class token). Each casts its
// variable to its input's dtype, as the normalizations do.

import { inDType } from "../activations/shared.js";
import { getDType } from "../core/dtype/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape } from "../core/graph/shape.js";
import { Constant, Zeros } from "../initializers/index.js";
import { Layer, requireInitializer, requireRegularizer } from "./layer.js";

// Checks what a layer of a parameter of `size` values is called on: floats, which its parameter
// is cast to, with `size` features (the last axis), as the input it was built for had.
function requireFeatures(layer, x, size, verb) {
    if (getDType(x.dtype).kind !== "float") {
        throw new TypeError(`Layer "${layer.name}" ${verb} float values, but its input is ${x.dtype}.`);
    }
    if (x.shape.at(-1) !== size) {
        throw new RangeError(`Layer "${layer.name}" was built for inputs of ${size} features (the last axis), but it is used on ${formatShape(x.shape)}.`);
    }
}

/**
 * The input times a trained factor per channel (the last axis), "gamma", which starts at
 * `initialValue`: a residual branch that starts small, as torchvision's ConvNeXt and timm's
 * vision transformers scale theirs. Any input [batch, ..., channels].
 */
export class LayerScale extends Layer {
    static typeName = "layerScale";
    static stepwise = true;
    static className = "LayerScale";
    static options = ["initialValue", "regularizer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - initialValue: every factor's starting value. Default 1e-6, as torchvision's ConvNeXt.
     * - regularizer:  a term of the factors that training minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { initialValue = 1e-6 } = options;
        if (typeof initialValue !== "number" || !Number.isFinite(initialValue)) {
            throw new TypeError(`Layer "${this.name}": "initialValue" must be a finite number.`);
        }
        this.initialValue = initialValue;
        this.regularizer = requireRegularizer(this, "regularizer", options.regularizer);
    }

    build([shape]) {
        if (shape.length < 1) {
            throw new RangeError(`Layer "${this.name}" takes inputs [batch, ..., channels], but got one of ${formatShape(shape)} besides the batch dimension.`);
        }
        this.gamma = this.addVariable("gamma", [shape.at(-1)], { "initializer": new Constant({ "value": this.initialValue }), "regularizer": this.regularizer });
    }

    call([x], ops) {
        requireFeatures(this, x, this.gamma.shape[0], "scales");
        return ops.mul(x, inDType(ops, ops.read(this.gamma), x.dtype));
    }
}

/**
 * A trained vector, "token", put before each sample's steps: [batch, steps, features] gives
 * [batch, 1 + steps, features], the vector first. A vision transformer's class token, whose
 * output the classifier reads (torchvision's `class_token`, transformers' `cls_token`).
 */
export class ClassToken extends Layer {
    static typeName = "classToken";
    static className = "ClassToken";
    static options = ["initializer", "regularizer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - initializer: of the vector. Default Zeros, as torchvision's vision transformer.
     * - regularizer: a term of the vector that training minimises. Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { initializer = new Zeros() } = options;
        this.initializer = requireInitializer(this, "initializer", initializer, "Zeros");
        this.regularizer = requireRegularizer(this, "regularizer", options.regularizer);
    }

    build([shape]) {
        if (shape.length !== 2) {
            throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, features], but got an input of ${formatShape(shape)} besides the batch dimension.`);
        }
        this.token = this.addVariable("token", [shape[1]], { "initializer": this.initializer, "regularizer": this.regularizer });
    }

    call([x], ops) {
        if (x.shape.length !== 3 || !isBatch(x.shape[0])) {
            throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, features], but got ${formatShape(x.shape)}.`);
        }
        const features = this.token.shape[0];
        requireFeatures(this, x, features, "puts a vector before");
        const token = ops.reshape(inDType(ops, ops.read(this.token), x.dtype), [1, 1, features]);
        return ops.concat([ops.broadcastTo(token, [x.shape[0], 1, features]), x], 1);
    }
}
