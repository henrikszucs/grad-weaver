// Public gw.compiler: hooks into how a model's steps are compiled for a backend. So far
// registerRewrite(): a rule that replaces a pattern of ops by one composite op, where the backend
// runs it with a kernel of its own (see "Hardware-specific optimization" in
// docs/plans/2026-11-27-core-architecture.md). The rules apply to each backend's compiled program,
// after autodiff, so saved models never hold their replacements; compile.rewrites: false turns
// them off. The compiler itself is internal (core/compiler/).

import { registerRewrite as registerInternal } from "../core/compiler/rewrite.js";

// What a rule may hold.
const FIELDS = ["name", "version", "replacement", "priority", "match"];

/**
 * Registers a rewrite rule. See the declarations (compiler.RewriteRule) for its fields; the
 * internal registry checks them (a replacement must be a composite op, whose decomposition is
 * the pattern).
 */
export function registerRewrite(rule) {
    if (rule === null || typeof rule !== "object") {
        throw new TypeError("compiler.registerRewrite() takes a rule, an object.");
    }
    for (const field of Object.keys(rule)) {
        if (!FIELDS.includes(field)) {
            throw new TypeError(`Rewrite rule "${String(rule.name)}": unknown field "${field}". A rule has ${FIELDS.join(", ")}.`);
        }
    }
    registerInternal(rule);
}
