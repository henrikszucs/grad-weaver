// Names of layers, losses and metrics: their default names, the type name and a counter
// ("dense_1"); the check of a given name; and the scopes that the model's own parts take in its
// graph, which a layer's name may not be.
//
// The type name comes from a static `typeName` on the class. Built-in classes must set it:
// the build shortens class names, so `constructor.name` would be a meaningless letter in the
// bundles. Classes written by users fall back to their class name, which is theirs to keep
// stable (a class that goes through a minifier should set `typeName`).
//
// A generated name is for people to read: it depends on how many objects were created before.
// Nothing that must be repeatable is derived from it; see the seed names in model/build/layers.js.

const counters = new Map();

/**
 * The scope of nodes the model emits for its own parts: a loss's ("loss:<name>"), a metric's
 * ("metric:<name>") or the optimizer's. Every other scope is a layer's.
 */
export function isBuiltInScope(scope) {
    return scope === "optimizer" || scope.startsWith("loss:") || scope.startsWith("metric:");
}

/** Throws unless `name` is a non-empty string (or undefined, for a default name); `what` is whose. */
export function requireName(name, what) {
    if (name !== undefined && (typeof name !== "string" || name === "")) {
        throw new TypeError(`${what} name must be a non-empty string.`);
    }
}

export function typeNameOf(instance) {
    const constructor = Object.getPrototypeOf(instance).constructor;
    if (typeof constructor.typeName === "string") {
        return constructor.typeName;
    }
    const name = constructor.name || "custom";
    return name.charAt(0).toLowerCase() + name.slice(1);
}

// The next unused name of a type: "dense_1", "dense_2", ... in creation order.
export function nextName(type) {
    const count = (counters.get(type) ?? 0) + 1;
    counters.set(type, count);
    return `${type}_${count}`;
}
