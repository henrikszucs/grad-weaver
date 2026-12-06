// Options objects: an option that is not one of those its taker has is refused, so that a
// misspelt one ("unit" for "units", "epoch" for "epochs") is an error where it is given, not a
// default taken silently. Two kinds: the options of a function or method (gw.model.create(),
// fit(), a Dataset, ...), checked against a list of names, and the options of a built-in class
// that users extend (initializers, layers, losses, metrics, optimizers), checked against what
// the class declares.

/**
 * Checks an options object: an object, with no option but those named in `known`. `what` names
 * it in a message ("The options of fit()"). Returns the options. An array is no options object.
 */
export function requireOptions(options, known, what) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
        throw new TypeError(`${what} must be an object.`);
    }
    const unknown = Object.keys(options).filter((name) => !known.includes(name));
    if (unknown.length > 0) {
        throw new TypeError(`${what}: there is no option ${unknown.map((name) => `"${name}"`).join(", ")}. The options: ${known.join(", ")}.`);
    }
    return options;
}

// The options a class takes: its own and those of every class it extends.
function optionsOf(type) {
    const names = new Set();
    for (let each = type; typeof each === "function"; each = Object.getPrototypeOf(each)) {
        if (Object.hasOwn(each, "options")) {
            each.options.forEach((name) => names.add(name));
        }
    }
    return names;
}

/**
 * Checks the options a constructor was given: an object, and for a built-in class (`type`, the
 * class being created: `new.target`) only options it has. `what` names the options in a message
 * ("Layer options"), and `namespace` is where the class lives ("layers"). Returns the options.
 *
 * A built-in class declares its own options as `static options` (names) and its name as
 * `static className` (class names do not survive the build); the options of the classes it
 * extends are its options too. A class written by a user declares neither and is not checked:
 * it takes options of its own, which it passes on to the class it extends.
 */
export function requireClassOptions(options, type, what, namespace) {
    if (options === null || typeof options !== "object") {
        throw new TypeError(`${what} must be an object.`);
    }
    if (typeof type === "function" && Object.hasOwn(type, "options") && Object.hasOwn(type, "className")) {
        const known = optionsOf(type);
        for (const name of Object.keys(options)) {
            if (!known.has(name)) {
                throw new TypeError(`gw.${namespace}.${type.className} has no option "${name}". Its options: ${[...known].join(", ")}.`);
            }
        }
    }
    return options;
}
