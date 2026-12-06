// Embedding: turns integer indices into trained vectors, with a gather from its table; and
// PositionEmbedding: adds a trained vector to each position of a sequence.

import { getDType } from "../core/dtype/index.js";
import { formatShape } from "../core/graph/shape.js";
import { RandomUniform } from "../initializers/index.js";
import { Layer, requireInitializer } from "./layer.js";

/**
 * Turns integer indices into trained vectors: index i gives row i of a table of `inputDim` rows
 * of `outputDim` numbers. An input [batch, ...] gives [batch, ..., outputDim]. Float inputs are
 * converted to int32 first. An index outside 0 to inputDim - 1 gives zeros.
 */
export class Embedding extends Layer {
    static typeName = "embedding";
    static className = "Embedding";
    static options = ["inputDim", "outputDim", "embeddingsInitializer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - inputDim:              the number of rows: indices go from 0 to inputDim - 1
     * - outputDim:             the length of each vector
     * - embeddingsInitializer: default RandomUniform (from -0.05 to 0.05)
     */
    constructor(options = {}) {
        super(options);
        const { inputDim, outputDim, embeddingsInitializer = new RandomUniform() } = options;
        for (const [option, value] of [["inputDim", inputDim], ["outputDim", outputDim]]) {
            if (!Number.isInteger(value) || value < 1) {
                throw new TypeError(`Layer "${this.name}": "${option}" must be a positive integer.`);
            }
        }
        requireInitializer(this, "embeddingsInitializer", embeddingsInitializer, "RandomUniform");
        this.inputDim = inputDim;
        this.outputDim = outputDim;
        this.embeddingsInitializer = embeddingsInitializer;
    }

    build() {
        this.embeddings = this.addVariable("embeddings", [this.inputDim, this.outputDim], { "initializer": this.embeddingsInitializer });
    }

    call([x], ops) {
        const indices = getDType(x.dtype).kind === "int" ? x : ops.cast(x, "int32");
        return ops.gather(ops.read(this.embeddings), indices);
    }
}

/**
 * Adds to each position of a sequence a trained vector of its own, as GPT-2 learns where its
 * tokens are: an input [batch, steps, features] keeps its shape, and step i gets row i of a table
 * [steps, features] added. Put it after an Embedding, so that the layers after it can tell the
 * positions apart (attention by itself cannot).
 */
export class PositionEmbedding extends Layer {
    static typeName = "positionEmbedding";
    static className = "PositionEmbedding";
    static options = ["embeddingsInitializer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - embeddingsInitializer: default RandomUniform (from -0.05 to 0.05)
     */
    constructor(options = {}) {
        super(options);
        const { embeddingsInitializer = new RandomUniform() } = options;
        this.embeddingsInitializer = requireInitializer(this, "embeddingsInitializer", embeddingsInitializer, "RandomUniform");
    }

    build([shape]) {
        if (shape.length < 2) {
            throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, features], but got an input of ${formatShape(shape)} besides the batch dimension.`);
        }
        this.positions = this.addVariable("positions", shape, { "initializer": this.embeddingsInitializer });
    }

    call([x], ops) {
        if (getDType(x.dtype).kind !== "float") {
            throw new TypeError(`Layer "${this.name}" adds to float values, but its input is ${x.dtype}.`);
        }
        return ops.add(x, ops.read(this.positions));
    }
}
