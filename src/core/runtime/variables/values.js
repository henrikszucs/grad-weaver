// What every variable store does with values: a variable's starting values, and the check
// that values set fit the variable.

import { getDType, valuesFrom } from "../../dtype/index.js";
import { formatShape, sizeOf } from "../../graph/shape.js";
import { Random } from "../../random.js";

// The starting values of a variable: from its initializer, from fixed initial values, or zeros.
// Where the engine has no array of that size (its RangeError: "Array buffer allocation failed",
// "invalid array length"), the error names the variable.
export function initialValues(variable) {
    try {
        return made(variable);
    } catch (error) {
        if (!(error instanceof RangeError) || error.message.startsWith("Variable ")) {
            throw error;
        }
        throw new RangeError(`Variable "${variable.name}" (${variable.masterDType}, shape ${formatShape(variable.shape)}: ${sizeOf(variable.shape)} elements) is more than this engine makes the starting values of: ${error.message}`, { "cause": error });
    }
}

function made(variable) {
    const size = sizeOf(variable.shape);
    let values;
    if (variable.initializer) {
        // Each variable draws from its own stream, named after it, so starting weights do not
        // depend on the order in which variables are created.
        values = variable.initializer.initialize([...variable.shape], new Random(variable.initializer.seed, variable.seedName));
    } else if (variable.initialValue !== null) {
        values = variable.initialValue;
    } else {
        const { array, packed } = getDType(variable.masterDType);
        if (!packed) {
            // Zeros are zeros in every native dtype: its own array, with no float64 copy to
            // convert (three times a large variable's memory, for values that a loaded model
            // replaces at once).
            return new array(size);
        }
        // A packed dtype says what 0 becomes (a codebook may not hold it).
        values = new Float64Array(size);
    }
    if (values.length !== size) {
        throw new RangeError(`Variable "${variable.name}" has shape ${formatShape(variable.shape)}, but its initial value has ${values.length} elements.`);
    }
    return valuesFrom(values, variable.masterDType);
}

// Checks that `data` is in a variable's host representation.
export function requireFit(variable, data) {
    if (data.constructor !== getDType(variable.masterDType).array || data.length !== sizeOf(variable.shape)) {
        throw new TypeError(`Value does not fit variable "${variable.name}" (${variable.masterDType}, shape ${formatShape(variable.shape)}).`);
    }
}
