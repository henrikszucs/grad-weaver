// Embedding: turns integer indices into trained vectors, with a gather from its table.

import { getDType } from "../core/dtype/index.js";
import { RandomUniform } from "../initializers/index.js";
import { Layer, requireInitializer } from "./layer.js";

/**
 * Turns integer indices into trained vectors: index i gives row i of a table of `inputDim` rows
 * of `outputDim` numbers. An input [batch, ...] gives [batch, ..., outputDim]. Float inputs are
 * converted to int32 first. An index outside 0 to inputDim - 1 gives zeros.
 */
export class Embedding extends Layer {
    static typeName = "embedding";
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
