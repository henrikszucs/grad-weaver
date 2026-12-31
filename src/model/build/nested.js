// What the build of a model takes of the Nested layers it holds (layers/nested/;
// docs/plans/done/2026-12-31-nested-models.md): where their weights start, the held models' values
// as kept, read when the model is ready (`incoming`, as an imported model's values come: runner.js
// ready()), so that none is drawn; and their layers as the model's description lists them
// (summary(), importWeights()), each under the Nested layer node's name.

import { Nested } from "../../layers/nested/index.js";
import { keptValues } from "../weights.js";

/**
 * The `incoming` of a model whose build took the layers `taken` (their states, index.js): for each
 * Nested layer, its weights read from the model it holds and placed under their names here, in
 * what each is kept in here; with `names`, those it fills, and `close()`. Null without one.
 */
export function nestedIncoming(taken) {
    const held = taken.map((state) => state.original).filter((layer) => layer instanceof Nested).map((layer) => layer.held);
    if (held.length === 0) {
        return null;
    }
    const incoming = async (place) => {
        for (const { side, plan, weights } of held) {
            // What the held model keeps each in, which its values come in.
            const kept = new Map(plan.weights.map(({ variable }) => [variable.name, variable.masterDType]));
            await side.read([...weights.keys()], (name, values) => {
                const variable = weights.get(name);
                return place(variable.name, keptValues(values, kept.get(name), variable.masterDType));
            });
        }
    };
    const names = new Set(held.flatMap(({ weights }) => [...weights.values()].map((variable) => variable.name)));
    return Object.assign(incoming, { names, "close": () => {} });
}

/**
 * The rows of the description (build/index.js `described`) of a Nested layer node `layer`: the
 * layers of the model it holds that its passes go through, named "<node>/<name>", their weights'
 * prefixes under the layer's.
 */
export function nestedRows(layer) {
    const { held } = layer;
    const prefixed = (row) => ({ ...row, "prefix": `${held.prefix}/${row.prefix}`, "inner": row.inner.map(prefixed) });
    return held.plan.rows.map((row) => ({ ...prefixed(row), "name": `${layer.name}/${row.name}`, "nested": layer.name }));
}
