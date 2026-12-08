// The pages of the documentation, in reading order and in groups: the side navigation, the drawer
// and the previous and next links are made from this list. A group with `open` is unfolded at
// first; the others are folded unless the page shown is in them. A page may have subpages (`pages`),
// which the navigation shows in a submenu under it. A page's file is pages/docs/<slug>.html, a
// subpage's pages/docs/<page>/<slug>.html; sw.js lists each for offline use
// (tests/website.test.js checks both). A subpage's slug is never one of its page's section ids,
// which share its addresses (#/docs/<page>/<subpage> and #/docs/<page>/<section>).

export const DOCS = [
    {
        "group": "Basics",
        "open": true,
        "pages": [
            { "slug": "getting-started", "title": "Getting started", "icon": "rocket_launch" },
            { "slug": "models", "title": "Models and training", "icon": "model_training" },
            { "slug": "data", "title": "Tensors and datasets", "icon": "dataset" }
        ]
    },
    {
        "group": "Going further",
        "pages": [
            { "slug": "backends", "title": "Backends and devices", "icon": "memory" },
            { "slug": "custom", "title": "Custom layers and ops", "icon": "extension" },
            { "slug": "saving", "title": "Saving and smaller models", "icon": "save" }
        ]
    },
    {
        "group": "Performance",
        "pages": [
            { "slug": "training", "title": "Training faster", "icon": "speed" },
            { "slug": "inference", "title": "Faster predictions", "icon": "bolt" },
            { "slug": "comparison", "title": "Speed comparison", "icon": "compare" }
        ]
    },
    {
        "group": "Third-party support",
        "pages": [
            {
                "slug": "export",
                "title": "Model export",
                "icon": "output",
                "pages": [
                    { "slug": "pytorch", "title": "PyTorch" },
                    { "slug": "onnx", "title": "ONNX" },
                    { "slug": "tensorflow", "title": "TensorFlow" }
                ]
            },
            {
                "slug": "import",
                "title": "Model import",
                "icon": "input",
                "pages": [
                    { "slug": "pytorch", "title": "PyTorch" },
                    { "slug": "onnx", "title": "ONNX" },
                    { "slug": "tensorflow", "title": "TensorFlow" }
                ]
            }
        ]
    },
    {
        "group": "Reference",
        "open": true,
        "pages": [
            { "slug": "api", "title": "API overview", "icon": "menu_book" },
            {
                "slug": "layers",
                "title": "Layers",
                "icon": "layers",
                "pages": [
                    { "slug": "core", "title": "Core, shapes and merging" },
                    { "slug": "activation", "title": "Activation layers" },
                    { "slug": "convolution", "title": "Convolution and pooling" },
                    { "slug": "resizing", "title": "Resizing, cropping and padding" },
                    { "slug": "normalization", "title": "Normalization, dropout and noise" },
                    { "slug": "sequences", "title": "Sequences and attention" }
                ]
            },
            { "slug": "losses", "title": "Losses", "icon": "trending_down" },
            { "slug": "metrics", "title": "Metrics", "icon": "monitoring" },
            { "slug": "optimizers", "title": "Optimizers", "icon": "tune" },
            {
                "slug": "ops",
                "title": "Ops",
                "icon": "functions",
                "pages": [
                    { "slug": "values", "title": "Values and shapes" },
                    { "slug": "arithmetic", "title": "Arithmetic" },
                    { "slug": "functions", "title": "Functions" },
                    { "slug": "comparisons", "title": "Comparisons and logic" },
                    { "slug": "activations", "title": "Activations" },
                    { "slug": "products", "title": "Products, convolutions, pooling and resampling" },
                    { "slug": "reductions", "title": "Reductions and normalization" },
                    { "slug": "attention", "title": "Attention and quantization" }
                ]
            }
        ]
    }
];

/**
 * Every page of the documentation, each followed by its subpages, in reading order:
 * { path, title, icon, group, parent }, where `path` names its file and address ("ops",
 * "ops/arithmetic") and `parent` is its page's entry, or null.
 */
export const DOC_PAGES = DOCS.flatMap(({ group, pages }) => pages.flatMap((page) => {
    const entry = { "path": page.slug, "title": page.title, "icon": page.icon, group, "parent": null };
    const children = (page.pages ?? []).map((child) => ({ "path": `${page.slug}/${child.slug}`, "title": child.title, "icon": child.icon ?? null, group, "parent": entry }));
    return [entry, ...children];
}));
