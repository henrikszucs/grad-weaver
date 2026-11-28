// Public gw.activations: activation functions by name.
// An activation is a function (x, ops) => value that emits ops, like everything else a layer does.

const registry = new Map();

// Registers an activation under a name, so layers can refer to it as a string.
export function define(name, activation) {
    if (typeof name !== "string" || name === "") {
        throw new TypeError("An activation needs a non-empty name.");
    }
    if (typeof activation !== "function") {
        throw new TypeError(`Activation "${name}" must be a function (x, ops) => value.`);
    }
    if (registry.has(name)) {
        throw new Error(`Activation "${name}" is already defined.`);
    }
    registry.set(name, activation);
}

// Turns what a layer was given (a name, a function, or nothing) into a function.
export function resolve(activation) {
    if (activation === undefined || activation === null) {
        return registry.get("linear");
    }
    if (typeof activation === "function") {
        return activation;
    }
    const found = registry.get(activation);
    if (!found) {
        throw new Error(`Unknown activation "${String(activation)}". Known activations: ${[...registry.keys()].join(", ")}.`);
    }
    return found;
}

define("linear", (x) => x);
define("relu", (x, ops) => ops.relu(x));
define("sigmoid", (x, ops) => ops.sigmoid(x));
// Along the last axis: the outputs of a sample become probabilities that add up to 1.
define("softmax", (x, ops) => ops.softmax(x));
