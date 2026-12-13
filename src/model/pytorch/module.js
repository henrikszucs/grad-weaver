// The text of the generated model.py: a class Model(nn.Module) whose weights live in one
// submodule per layer (a variable "dense_1/kernel" is self.dense_1.kernel, and its key in the
// state dict "dense_1.kernel"), whose forward() is the model's inference pass, and a load()
// that makes one with the weights of model.safetensors. Larger constants are buffers in
// `self.constants`, saved with the weights; a scalar is written as a number.

import { getDType } from "../../core/dtype/index.js";
import { formatShape } from "../../core/graph/shape.js";
import { neededNodes } from "../../core/runtime/step.js";
import { hasTorchDType, storageDType, torchDType } from "./dtypes.js";
import { cannotExport, writeStatements } from "./forward.js";
import { HELPERS } from "./helpers.js";
import { commentText, Names } from "./names.js";

const indent = (lines, depth) => lines.map((line) => (line === "" ? "" : `${"    ".repeat(depth)}${line}`));
const sizes = (shape) => (shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(", ")})`);

/**
 * The module of a model's inference pass, from its graph (deserialized), the names of its graph
 * inputs ("input:<layer>") and its outputs. Returns { source, tensors }: the text of model.py and
 * what model.safetensors holds, [{ key, dtype, shape, variable }] for a variable (by name) and
 * [{ key, dtype, shape, values }] for a constant.
 */
export function pythonModule(graph, inputNames, outputs, version, weightsFile = "safetensors") {
    const init = [];
    const tensors = [];
    // Submodules and weights, by GradWeaver path: "dense_1" -> { python, names }.
    const top = { "python": "self", "key": "", "names": new Names(["constants"]), "children": new Map() };
    const holder = (path) => {
        let module = top;
        for (const segment of path) {
            if (!module.children.has(segment)) {
                const identifier = module.names.take(segment);
                const child = { "python": `${module.python}.${identifier}`, "key": `${module.key}${identifier}.`, "names": new Names(), "children": new Map() };
                module.children.set(segment, child);
                init.push(`${child.python} = nn.Module()`);
            }
            module = module.children.get(segment);
        }
        return module;
    };
    const weights = new Map();
    let constants = 0;
    const module = {
        "names": new Names(["self", "batch", "device", "torch", "nn", "F"]),
        // A variable as its module holds it, in its own dtype (see storageDType()); the value
        // that a read gives: { text, dtype }, in the dtype it has in PyTorch.
        "parameter": (node) => {
            const variable = graph.getVariable(node.attrs.variable);
            const storage = storageDType(variable.dtype);
            if (storage === null) {
                throw cannotExport(`PyTorch has no dtype ${variable.dtype}, which variable "${variable.name}" is kept in`, node);
            }
            if (!weights.has(variable.name)) {
                const path = variable.name.split("/");
                const owner = holder(path.slice(0, -1));
                const identifier = owner.names.take(path.at(-1));
                const empty = `torch.empty(${sizes(variable.shape)}, dtype=${torchDType(storage)})`;
                const trained = variable.trainable && getDType(storage).kind === "float";
                init.push(trained ? `${owner.python}.${identifier} = nn.Parameter(${empty})` : `${owner.python}.register_buffer("${identifier}", ${empty})`);
                tensors.push({ "key": `${owner.key}${identifier}`, "dtype": storage, "shape": variable.shape, "variable": variable.name });
                weights.set(variable.name, `${owner.python}.${identifier}`);
            }
            const text = weights.get(variable.name);
            // A read gives the master dtype: for a narrow weight saved narrow, its value widened.
            if (variable.masterDType === variable.dtype || !hasTorchDType(variable.masterDType)) {
                return { text, "dtype": storage };
            }
            return { "text": `${text}.to(${torchDType(variable.masterDType)})`, "dtype": variable.masterDType };
        },
        "buffer": (node) => {
            if (constants === 0) {
                init.push("self.constants = nn.Module()");
            }
            const identifier = `c${constants++}`;
            const { value, shape, dtype } = node.attrs;
            init.push(`self.constants.register_buffer("${identifier}", torch.empty(${sizes(shape)}, dtype=${torchDType(dtype)}))`);
            tensors.push({ "key": `constants.${identifier}`, dtype, shape, "values": value });
            return `self.constants.${identifier}`;
        }
    };

    // The inputs, in the dtype the model takes them in.
    const values = new Map();
    const inputs = inputNames.map((name) => {
        const tensor = graph.inputs.get(name);
        if (!hasTorchDType(tensor.dtype)) {
            throw cannotExport(`PyTorch has no dtype ${tensor.dtype}, which model input "${commentText(name.replace(/^input:/, ""))}" takes`, tensor.node);
        }
        const python = module.names.take(name.replace(/^input:/, ""));
        values.set(tensor, { "text": python, "dtype": tensor.dtype });
        return { python, tensor };
    });
    const used = { "helpers": new Set(), "batch": false, "device": false };
    // The nodes that the outputs depend on, in the graph's order.
    const nodes = [...neededNodes(outputs, [])].sort((a, b) => a.id - b.id);
    const statements = writeStatements(nodes, values, module, used);
    const first = inputs[0].python;
    const forward = [
        ...inputs.map(({ python, tensor }) => `${python} = ${python}.to(${torchDType(tensor.dtype)})`),
        ...(used.batch ? [`batch = ${first}.shape[0]`] : []),
        ...(used.device ? [`device = ${first}.device`] : []),
        ...statements,
        `return ${outputs.map((output) => values.get(output).text).join(", ")}`
    ];
    // In a docstring: nothing that could end it (dtype names are letters, digits and "_").
    const described = (tensors) => tensors.map((tensor) => `${formatShape(tensor.shape)} of ${tensor.dtype}`).join(", ").replace(/[^\w ,[\]]/g, "?");
    const source = [
        `# model.py: a model trained with GradWeaver ${version}, as a PyTorch module. Load it with`,
        "#",
        "#     from model import load",
        `#     model = load(\"model.${weightsFile === "pt" ? "pt" : "safetensors"}\")`,
        "#",
        weightsFile === "pt" ? "# which needs PyTorch alone." : "# which needs PyTorch and the safetensors package.",
        "",
        "import torch",
        "from torch import nn",
        "import torch.nn.functional as F",
        "",
        "",
        "class Model(nn.Module):",
        "    \"\"\"The model's inference pass, as GradWeaver's predict() runs it: dropout passes everything",
        "    and batch normalization uses its averages, also in train mode. Images are channels last.",
        `    Inputs: ${described(inputs.map(({ tensor }) => tensor))}.`,
        `    Outputs: ${described(outputs)}.\"\"\"`,
        "",
        "    def __init__(self):",
        "        super().__init__()",
        ...indent(init, 2),
        "",
        `    def forward(self, ${inputs.map(({ python }) => python).join(", ")}):`,
        ...indent(forward, 2),
        "",
        "",
        ...[...used.helpers].sort().flatMap((name) => [HELPERS[name], "", ""]),
        ...(weightsFile === "pt" ? [
            "def load(path=\"model.pt\"):",
            "    \"\"\"A Model with the weights of `path`, in eval mode.\"\"\"",
            "    model = Model()",
            "    model.load_state_dict(torch.load(path, weights_only=True))",
            "    return model.eval()"
        ] : [
            "def load(path=\"model.safetensors\"):",
            "    \"\"\"A Model with the weights of `path`, in eval mode.\"\"\"",
            "    from safetensors.torch import load_file",
            "    model = Model()",
            "    model.load_state_dict(load_file(path))",
            "    return model.eval()"
        ]),
        ""
    ].join("\n");
    return { source, tensors };
}
