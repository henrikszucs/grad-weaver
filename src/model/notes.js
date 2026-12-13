// What model.diagnostics() lists of a model on a resource: the compiler's notes on its steps there,
// merged and in words (core/compiler/diagnostics.js). The notes kept with a model itself, of how it
// was made, join them here.

import { summarize } from "../core/compiler/diagnostics.js";

/**
 * The diagnostics of a model on `resource`, warnings first: `built` is what model/build made of it,
 * `runner` its runner (runner.js).
 */
export function diagnosticsOf(built, runner, resource) {
    return summarize(runner.notesOf(resource), resource, built.masterVariables, built.manyOps);
}
