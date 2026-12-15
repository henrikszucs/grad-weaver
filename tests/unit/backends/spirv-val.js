// spirv-val, where the Vulkan SDK (or the package spirv-tools) has put it on the PATH: the skip
// reason of the tests that use it, and the validation of SPIR-V modules for Vulkan 1.3. Used by
// the "vulkan" backend's unit tests (vulkan-driver.test.js, vulkan-wgsl.test.js).

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

const found = spawnSync("spirv-val", ["--version"], { "encoding": "utf8" });

// false where spirv-val runs here, else why a test that needs it skips.
export const spirvValSkip = found.status === 0 ? false : "spirv-val is not on the PATH (the Vulkan SDK, or the package spirv-tools)";

/** The messages of spirv-val for each module (Uint32Arrays) it finds invalid, by its label. */
export function invalidModules(modules) {
    const folder = mkdtempSync(path.join(tmpdir(), "gradweaver-spirv-"));
    try {
        return Object.entries(modules).flatMap(([label, words], index) => {
            const file = path.join(folder, `module-${index}.spv`);
            writeFileSync(file, new Uint8Array(words.buffer, words.byteOffset, words.byteLength));
            const result = spawnSync("spirv-val", ["--target-env", "vulkan1.3", file], { "encoding": "utf8" });
            return result.status === 0 ? [] : [`${label}: ${result.stderr || result.stdout}`];
        });
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}
