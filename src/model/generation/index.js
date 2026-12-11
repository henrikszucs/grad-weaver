// Text generation with a model built with `generation: true` (see "Text generation" in
// docs/plans/done/2026-12-10-training-essentials.md): model.generate() (generate.js) and model.decoder()
// (decoder.js), both on a Stepper (stepper.js), which runs the decoding pass token by token.

import { generate } from "./generate.js";
import { Stepper } from "./stepper.js";

export { Decoder } from "./decoder.js";

/** model.generate() on a model's built parts and runner: its states freed at the end. */
export async function generateOn(built, runner, prompt, options) {
    const stepper = new Stepper(built, runner);
    try {
        return await generate(stepper, prompt, options);
    } finally {
        stepper.dispose();
    }
}
