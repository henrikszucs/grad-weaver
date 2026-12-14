// Text generation with a model built with `generation: true` (see "Text generation" in
// docs/plans/done/2026-12-10-training-essentials.md): model.generate() (generate.js) and model.decoder()
// (decoder.js), both on a Stepper (stepper.js), which runs the decoding pass token by token.

import { generate } from "./generate.js";
import { Stepper } from "./stepper.js";

export { Decoder } from "./decoder.js";

/**
 * model.generate() on a model's built parts and runner: its states freed at the end. With
 * options.weights "average", every step reads the weights' running averages (model/averages.js)
 * through stores made once for the call.
 */
export async function generateOn(built, runner, prompt, options) {
    let read = null;
    const stepper = new Stepper(built, { "decodeStep": (name, feeds) => runner.decodeStep(name, feeds, read?.stores ?? null) });
    try {
        const { weights = "declared" } = options ?? {};
        if (weights !== "declared" && weights !== "average") {
            throw new TypeError("generate(): \"weights\" must be \"declared\" or \"average\".");
        }
        const averaged = await runner.averagedFor(weights, "generate()");
        read = averaged === null ? null : await runner.averagedStores(averaged);
        return await generate(stepper, prompt, options);
    } finally {
        stepper.dispose();
        read?.dispose();
    }
}
