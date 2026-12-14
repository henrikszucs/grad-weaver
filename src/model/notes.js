// What model.diagnostics() lists of a model on a resource: the compiler's notes on its steps there,
// merged and in words (core/compiler/diagnostics.js), and the notes kept with the model itself, of
// how it was made (an import's: what it converted, and how), which have no resource and are listed
// on every resource. Kept notes are not saved in a file: they describe a conversion, which a model
// saved and imported again does not go through.

import { byLevel, summarize } from "../core/compiler/diagnostics.js";

/**
 * The diagnostics of a model on `resource`, warnings first: `built` is what model/build made of it,
 * `runner` its runner (runner.js).
 */
export function diagnosticsOf(built, runner, resource) {
    const steps = summarize(runner.notesOf(resource), resource, built.masterVariables, built.manyOps);
    const kept = [...built.notes ?? [], ...built.exportNotes ?? []].map((note) => ({ ...note, "ops": [...note.ops ?? []], "layers": [...note.layers ?? []] }));
    return [...steps, ...runner.distributionNotes(resource), ...kept].sort(byLevel);
}

/**
 * Keeps a note with a model (`built`: what model/build made of it), for diagnostics() to list on
 * every resource: { level: "warning" or "info", code (a DiagnosticCode, listed in
 * core/compiler/diagnostics.js), message, ops?, layers?, and what else its code says }, without
 * a resource.
 */
export function keepNote(built, { level, code, message, ops = [], layers = [], ...details }) {
    if ((level !== "warning" && level !== "info") || typeof code !== "string" || code === "" || typeof message !== "string") {
        throw new TypeError("A model's note has a level (\"warning\" or \"info\"), a code and a message.");
    }
    if ("resource" in details) {
        throw new TypeError("A model's note is about the model, and has no resource.");
    }
    built.notes = [...(built.notes ?? []), { level, code, message, ...details, "ops": [...ops], "layers": [...layers] }];
}

/**
 * Keeps what an export had to tell (`notes`, as keepNote() takes them) with a model, in place of
 * what the export before it told: diagnostics() lists them as the model's own notes.
 */
export function setExportNotes(built, notes) {
    built.exportNotes = notes.map(({ level, code, message, ops = [], layers = [], ...details }) => ({ level, code, message, ...details, "ops": [...ops], "layers": [...layers] }));
}
