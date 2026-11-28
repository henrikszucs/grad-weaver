// Default names for layers, losses and metrics: the type name and a counter ("dense_1").
//
// The type name comes from a static `typeName` on the class. Built-in classes must set it:
// the build shortens class names, so `constructor.name` would be a meaningless letter in the
// bundles. Classes written by users fall back to their class name, which is theirs to keep
// stable (a class that goes through a minifier should set `typeName`).
//
// A generated name is for people to read: it depends on how many objects were created before.
// Nothing that must be repeatable is derived from it; see the seed names in model/build/layers.js.

const counters = new Map();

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
