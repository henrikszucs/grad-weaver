// Python names and literals for the generated module: identifiers made from GradWeaver's names
// (a layer's name may hold any character but "/"), unique where they live, and numbers written
// so that Python reads exactly the value GradWeaver has.

const KEYWORDS = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "case", "class", "continue", "def", "del",
    "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "match",
    "nonlocal", "not", "or", "pass", "raise", "return", "try", "type", "while", "with", "yield"
];

// What a submodule or weight of torch.nn.Module must not hide: its methods and attributes.
const MODULE_ATTRIBUTES = [
    "T_destination", "add_module", "apply", "bfloat16", "buffers", "call_super_init", "children", "compile", "cpu", "cuda",
    "double", "dump_patches", "eval", "extra_repr", "float", "forward", "get_buffer", "get_extra_state", "get_parameter",
    "get_submodule", "half", "ipu", "load_state_dict", "modules", "mtia", "named_buffers", "named_children",
    "named_modules", "named_parameters", "parameters", "register_backward_hook", "register_buffer",
    "register_forward_hook", "register_forward_pre_hook", "register_full_backward_hook", "register_full_backward_pre_hook",
    "register_load_state_dict_post_hook", "register_load_state_dict_pre_hook", "register_module", "register_parameter",
    "register_state_dict_post_hook", "register_state_dict_pre_hook", "requires_grad_", "set_extra_state", "set_submodule",
    "share_memory", "state_dict", "to", "to_empty", "train", "training", "type", "xpu", "zero_grad"
];

const RESERVED = new Set([...KEYWORDS, ...MODULE_ATTRIBUTES]);

/**
 * An identifier like `name`: letters, digits and "_", not starting with a digit or "_" (which
 * nn.Module keeps for itself), and none of Python's or nn.Module's own. Names.take() makes it
 * unique; importWeights() looks for a weight under it (model/import/gradweaver.js).
 */
export function identifierOf(name) {
    let base = String(name).replace(/[^A-Za-z0-9_]/g, "_");
    if (base === "" || /^[0-9_]/.test(base)) {
        base = `x${base}`;
    }
    return RESERVED.has(base) ? `${base}_` : base;
}

// The identifiers taken in one place (a module's attributes, or forward()'s local names).
export class Names {
    constructor(reserved = []) {
        this.used = new Set(reserved);
    }

    // An identifier like `name` (identifierOf()), not taken yet.
    take(name) {
        const base = identifierOf(name);
        let candidate = base;
        for (let count = 2; this.used.has(candidate); count++) {
            candidate = `${base}_${count}`;
        }
        this.used.add(candidate);
        return candidate;
    }
}

/**
 * A name as the text of a one-line Python comment: printable ASCII as it is, and "?" for anything
 * else (a line end above all, which would end the comment and start a statement). A layer's name
 * comes from the model's author, or from a model file.
 */
export function commentText(name) {
    return String(name).replace(/[^\x20-\x7e]/g, "?");
}

/**
 * A number as a Python literal of a kind ("bool", "int" or "float"), which Python reads as the
 * same value: a float in the shortest form that gives back the same double (and so the same
 * float32 or float16, for a value of those), NaN, the infinities and -0 included.
 */
export function literal(value, kind) {
    if (kind === "bool") {
        return value ? "True" : "False";
    }
    if (kind === "int") {
        return String(value);
    }
    if (Number.isNaN(value)) {
        return "float(\"nan\")";
    }
    if (!Number.isFinite(value)) {
        return value > 0 ? "float(\"inf\")" : "-float(\"inf\")";
    }
    if (Object.is(value, -0)) {
        return "-0.0";
    }
    const text = String(value);
    return /[.e]/.test(text) ? text : `${text}.0`;
}
