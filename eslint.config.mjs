// ESLint flat config. Enforces the code style described in AGENTS.md.
import stylistic from "@stylistic/eslint-plugin";

export default [
    {
        // Build output, and the Python environments of the optional tests (PyTorch has .js files).
        "ignores": ["dist/", ".venvs/"]
    },
    {
        "files": ["**/*.js", "**/*.mjs", "**/*.cjs"],
        "plugins": {
            "@stylistic": stylistic
        },
        "rules": {
            // Strings use double quotes, even when they contain double quotes (escape them).
            // Template literals are allowed only when they interpolate or span lines.
            "@stylistic/quotes": ["error", "double", { "avoidEscape": false, "allowTemplateLiterals": "never" }],
            // 4-space indentation; `case` is indented one level inside `switch`.
            "@stylistic/indent": ["error", 4, { "SwitchCase": 1 }],
            // No tabs anywhere, not only in indentation.
            "@stylistic/no-tabs": "error",
            // No variable or import that nothing uses. Arguments may go unused: kernels, layers
            // and callbacks take a fixed list of them.
            "no-unused-vars": ["error", { "args": "none", "caughtErrors": "none" }]
        }
    }
];
