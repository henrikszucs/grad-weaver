// The weights of the objectives of a model with phases (build/phases.js), changed while the model
// lives: Model.setObjectiveWeights(). They are the model's `lossWeights` (its parts'), which
// every training step is fed (feeds.js), a saved model holds, and fit()'s "loss" is weighted by.

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

/**
 * Sets the weights of the objectives of the phases that `weights` names ({ <phase name>: one
 * number per objective of that phase }) in a model's built parts; the other phases keep theirs.
 * Nothing changes unless all of it fits.
 */
export function setObjectiveWeights(built, weights) {
    const { phases, lossWeights } = built.parts;
    if (!phases) {
        throw new Error("setObjectiveWeights(): this model has no phases. The weights of losses (\"lossWeights\") are set when a model is created or imported.");
    }
    if (!isObject(weights)) {
        throw new TypeError("setObjectiveWeights() takes an object: the name of a phase, and one number per objective of that phase.");
    }
    const changes = Object.entries(weights).map(([name, values]) => {
        const phase = phases.find((each) => each.name === name);
        if (phase === undefined) {
            throw new Error(`setObjectiveWeights(): the model has no phase "${name}". Its phases: ${phases.map((each) => `"${each.name}"`).join(", ")}.`);
        }
        if (!Array.isArray(values) || values.length !== phase.losses.length || !values.every(Number.isFinite)) {
            throw new TypeError(`setObjectiveWeights(): phase "${name}" needs one number per objective (${phase.losses.length}).`);
        }
        return [phase, values];
    });
    for (const [phase, values] of changes) {
        phase.losses.forEach((position, index) => {
            lossWeights[position] = values[index];
        });
    }
}
