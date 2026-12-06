// Add: the sum of its inputs, element by element, as a residual connection needs.

import { Layer } from "./layer.js";

/**
 * Adds up its inputs (two or more), element by element: x + layer(x) for a residual connection,
 * as a Transformer block has around its attention and its feed-forward layers. The inputs
 * broadcast against each other as add does (NumPy's rules), and their dtypes promote.
 */
export class Add extends Layer {
    static typeName = "add";
    static className = "Add";
    static options = [];

    call(inputs, ops) {
        if (inputs.length < 2) {
            throw new RangeError(`Layer "${this.name}" adds up two or more inputs, but ${inputs.length} is connected to it.`);
        }
        return inputs.slice(1).reduce((sum, input) => ops.add(sum, input), inputs[0]);
    }
}
