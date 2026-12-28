// Stand-ins of the desktop backends, which the browser build (src/build/library.js) bundles in
// place of desktop.js: "cuda" and "vulkan" by name, without their code. They are never available,
// so "auto" passes over them; a plugin's kernel for them still registers, as in the full build
// (registerKernel() checks the name); and the registry's refusal of one says which build has it.

import { INTERFACE_VERSION } from "./interface.js";

/** Why a stand-in's backend cannot be used here: the end of addResource()'s refusal. */
export const ABSENT = "is not in the browser build of GradWeaver (dist/gradweaver.browser.mjs): the full build, dist/gradweaver.mjs, has it, in Node.js 26.9 or later, Deno and Bun";

// A backend module (interface.js) that has a name and nothing else.
function standIn(name) {
    return {
        name,
        "interfaceVersion": INTERFACE_VERSION,
        "absent": ABSENT,
        async isAvailable() {
            return false;
        },
        listDevices() {
            return [];
        },
        async createDevice() {
            throw new Error(`Backend "${name}" ${ABSENT}.`);
        }
    };
}

export const cuda = standIn("cuda");
export const vulkan = standIn("vulkan");
