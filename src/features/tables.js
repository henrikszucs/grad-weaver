// The generated part of docs/architecture/backend-features.md, as Markdown: the dtypes and the ops
// by backend, and what a backend runs another way than the others, from what collect.js reads
// in the registries.

import { getDType } from "../core/dtype/index.js";
import { backends, dtypeRows, gaps, opRows, withoutWebAssembly } from "./collect.js";

const code = (name) => `\`${name}\``;
const quoted = (backend) => `\`"${backend}"\``;
const row = (cells) => `| ${cells.join(" | ")} |`;
const table = (head, rows) => [row(head), row(head.map(() => "---")), ...rows.map(row)].join("\n");

// The dtypes each backend holds, a row per dtype.
function dtypeTable() {
    const names = backends();
    // "webgpu" with "shader-f16" beside "webgpu".
    const columns = names.flatMap((name) => (name === "webgpu" ? [name, "webgpu+f16"] : [name]));
    const title = (column) => (column === "webgpu+f16" ? "`\"webgpu\"` with `shader-f16`" : quoted(column));
    const rows = dtypeRows().map(({ dtype, held, given }) => [code(dtype), ...columns.map((column) => {
        if (held[column] === null) {
            return (given[column] ?? []).length > 0 ? `host (the GPU gives it as the result of ${given[column].map(code).join(", ")})` : "host";
        }
        return held[column] === dtype ? "as it is" : `in ${held[column]}`;
    })]);
    return table(["Dtype", ...columns.map(title)], rows);
}

// The classes of dtypes a list is named by where it is all of one among `stored` (and several).
const CLASSES = [
    ["the floats", (dtype) => dtype.kind === "float"],
    ["the native dtypes", (dtype) => !dtype.packed],
    ["the packed dtypes", (dtype) => Boolean(dtype.packed)],
    ["the packed integers", (dtype) => Boolean(dtype.packed) && dtype.kind === "int"]
];

// A list of dtypes among those a device stores: by the name of its class, or one by one.
function listed(dtypes, stored) {
    for (const [name, belongs] of CLASSES) {
        const members = stored.filter((dtype) => belongs(getDType(dtype)));
        if (members.length > 1 && members.length === dtypes.length && members.every((dtype) => dtypes.includes(dtype))) {
            return name;
        }
    }
    return dtypes.join(", ");
}

// A cell of the op table: how a backend runs an op (statusOf() in collect.js).
function cell({ kind, names, kept, left, rest, generated }) {
    const shown = names.every((name) => name === "reference") ? "" : names.join(", ");
    let base;
    switch (kind) {
        case "graph":
            return "—";
        case "memory":
            return "shares memory";
        case "shapes":
            return "from shapes";
        case "parts":
        case "host": {
            const limited = names.filter((name) => name.endsWith("*"));
            return limited.length === 0 ? kind : `${kind} (kernels with limits: ${limited.join(", ")})`;
        }
        case "inherited":
            base = "`\"js\"` kernel";
            break;
        case "fused":
            base = generated === "js" ? "fused, as JavaScript" : "fused";
            break;
        default:
            base = shown === "" ? "kernel" : `kernel: ${shown}`;
    }
    if (left.length === 0) {
        return base;
    }
    const stored = [...kept, ...left];
    return kept.length <= left.length ? `${base}; for ${listed(kept, stored)}, else ${rest}` : `${base}; ${rest} for ${listed(left, stored)}`;
}

// The ops by backend: ops that every backend runs alike share a row, in the registry's order.
function opTable() {
    const names = backends();
    const groups = new Map();
    for (const { op, composite, on } of opRows()) {
        const cells = names.map((backend) => cell(on[backend]));
        const key = cells.join("|");
        const group = groups.get(key) ?? { "ops": [], cells };
        group.ops.push(composite ? `${code(op)}°` : code(op));
        groups.set(key, group);
    }
    return table(["Op", ...names.map(quoted)], [...groups.values()].map(({ ops, cells }) => [ops.join(", "), ...cells]));
}

// What each backend runs another way than the others, a line per backend.
function gapLists() {
    const found = gaps();
    const lines = backends().map((backend) => {
        const of = (kind) => found.filter((gap) => gap.backend === backend && gap.kind === kind).map((gap) => code(gap.op));
        const parts = of("parts");
        const host = of("host");
        const said = [
            ...(parts.length > 0 ? [`as its parts: ${parts.join(", ")}`] : []),
            ...(host.length > 0 ? [`on the host: ${host.join(", ")}`] : []),
            ...(backend === "wasm" ? [`on the \`"js"\` kernel where \`"js"\` has a faster one than its reference: ${withoutWebAssembly().map(code).join(", ") || "none"}`] : [])
        ];
        return `- ${quoted(backend)}: ${said.length > 0 ? said.join("; ") : "nothing"}`;
    });
    return lines.join("\n");
}

// What the cells of the op table say.
const LEGEND = [
    "- `—`: a value of the graph (an input, a constant, a variable read or assigned): no work of its own.",
    "- `shares memory`: the result is its input's memory; nothing runs.",
    "- `from shapes`: known when a step is planned for a batch size; nothing runs.",
    "- `fused`: an element-wise op, run by the backend's generated code, alone or with its element-wise neighbours as one loop or shader: JavaScript on `\"js\"`; on `\"wasm\"` WebAssembly for groups of float32 and bool values, JavaScript for other groups and for the ops marked `as JavaScript`; GLSL and WGSL on the GPUs, where each such op is also a kernel of its own (`<backend>.<op>.generated`).",
    "- `kernel`: a kernel of the backend's own for the op, with the names of its variants, the last part of `<backend>.<op>.<name>` as `model.plan()` shows it and `compile.kernels` forces it (without names: `js.<op>.reference` alone). `*` marks a variant with limits (shapes, attributes, texels of four values or four draw buffers on WebGL; on `\"wasm\"` float32 and float64 in the forms it takes): it runs where it applies and costs least, another kernel of the op otherwise, on `\"wasm\"` a `\"js\"` kernel.",
    "- `\"js\"` kernel: `\"wasm\"` has no kernel of its own for the op and runs the `\"js\"` kernels in its memory.",
    "- `parts`: a composite op (°) lowered to its decomposition, whose ops run as their own rows say.",
    "- `host`: no kernel of the GPU backend takes the op: it runs on the CPU with the `\"js\"` kernels, its values moved there and back.",
    "- `for …, else …` and `… for …`: the result dtypes the op's kernels take, where that is not every dtype the device stores (the table above), and how the op runs for the others. A dtype the device does not store runs on the host whatever the op."
];

/** The generated part of the document: what stands between its two markers. */
export function generatedTables() {
    const rows = opRows();
    return [
        "### Dtypes by backend",
        "",
        "What a device holds a tensor of each dtype in: as it is, in a wider dtype (each result rounded back to the dtype's values), or not at all: `host` is work that placement leaves to the CPU. The last four rows are dtypes made by name, at the limits of what the GPU backends hold.",
        "",
        dtypeTable(),
        "",
        "### Ops by backend",
        "",
        `The ${rows.length} ops of the registry, in its order; ops that every backend runs alike share a row. ° marks a composite op (${rows.filter(({ composite }) => composite).length} of them). A cell says:`,
        "",
        ...LEGEND,
        "",
        opTable(),
        "",
        "### What a backend runs another way",
        "",
        "Composite ops that another backend has a kernel for and this one runs as their parts, and ops that none of its kernels takes, which run on the host (the labels of the website's Ops pages):",
        "",
        gapLists()
    ].join("\n");
}
