// What every variable store does with values: a variable's starting values, and the check
// that values set fit the variable.

import { getDType, valuesFrom } from "../../dtype/index.js";
import { formatShape, sizeOf } from "../../graph/shape.js";
import { Random } from "../../random.js";

// The starting values of a variable: from its initializer, from fixed initial values, or zeros.
export function initialValues(variable) {
    const size = sizeOf(variable.shape);
    let values;
    if (variable.initializer) {
        // Each variable draws from its own stream, named after it, so starting weights do not
        // depend on the order in which variables are created.
        values = variable.initializer.initialize([...variable.shape], new Random(variable.initializer.seed, variable.seedName));
    } else if (variable.initialValue !== null) {
        values = variable.initialValue;
    } else {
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
