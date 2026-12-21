// The site's two books, the documentation (#/docs) and the lessons (#/learn): their pages in
// reading order and in groups, from which the side navigation, the drawer and the previous and
// next links are made. A group with `open` is unfolded at first; the others are folded unless the
// page shown is in them. A page may have subpages (`pages`), which the navigation shows in a
// submenu under it. A page's file is pages/<book>/<slug>.html, a subpage's
// pages/<book>/<page>/<slug>.html; sw.js lists each for offline use (tests/website/website.test.js checks
// both). A subpage's slug is never one of its page's section ids, which share its addresses
// (#/docs/<page>/<subpage> and #/docs/<page>/<section>).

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
            { "slug": "saving", "title": "Saving and smaller models", "icon": "save" },
            { "slug": "generation", "title": "Text generation", "icon": "edit_note" }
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
            { "slug": "formats", "title": "Formats", "icon": "description" },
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
            { "slug": "initializers", "title": "Initializers", "icon": "start" },
            { "slug": "regularizers", "title": "Regularizers", "icon": "compress" },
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

// The lessons, from what AI is to the networks of today: an introduction, then a group per
// level, each lesson with a line that says what it teaches (the Learn page lists them with it).
// Their overview, #/learn, is pages/learn.html; its sections are the levels', so a lesson's slug is
// never a level's id.
export const LESSONS = [
    {
        "group": "Introduction",
        "id": "introduction",
        "open": true,
        "description": "What this site is for, and what AI is: no code, and nothing to know beforehand.",
        "pages": [
            { "slug": "about-this-site", "title": "What this site is for", "icon": "waving_hand", "description": "A free and easy way for everybody to learn and build AI models: what is here, and where to start." },
            { "slug": "what-is-ai", "title": "What AI is", "icon": "account_tree", "description": "A map of the field: rule-based AI, machine learning, deep learning, and the large models inside it, such as LLMs." }
        ]
    },
    {
        "group": "Basics",
        "id": "basics",
        "open": true,
        "description": "What machine learning is, and how a network learns: no knowledge of it needed, only some JavaScript.",
        "pages": [
            { "slug": "what-is-machine-learning", "title": "What machine learning is", "icon": "lightbulb", "description": "Programs that learn a rule from examples instead of being told it, and the words for the parts." },
            { "slug": "data", "title": "Data as numbers", "icon": "data_array", "description": "Tensors, shapes, features and labels, and why data is split into training and test sets." },
            { "slug": "first-model", "title": "A first model: fitting a line", "icon": "show_chart", "description": "The smallest model there is, one weight and one bias, trained on points with GradWeaver." },
            { "slug": "learning", "title": "How a model learns", "icon": "trending_down", "description": "Loss, gradients and gradient descent, written out by hand, then the learning rate, batches and epochs." },
            { "slug": "neural-networks", "title": "Neural networks", "icon": "hub", "description": "Neurons, layers and activations, and why a network with a hidden layer can learn a curve that a line cannot." },
            { "slug": "classification", "title": "Classification", "icon": "category", "description": "Choosing one of several classes: scores, softmax, cross-entropy and accuracy." }
        ]
    },
    {
        "group": "Intermediate",
        "id": "intermediate",
        "open": true,
        "description": "Training a network that works on data it has not seen, and training it well.",
        "pages": [
            { "slug": "generalization", "title": "Overfitting and generalization", "icon": "query_stats", "description": "Learning the examples by heart instead of the rule, how validation shows it, and stopping early." },
            { "slug": "regularization", "title": "Regularization", "icon": "blur_on", "description": "Dropout, weight decay, noise and label smoothing: ways to make a network learn the rule." },
            { "slug": "optimizers", "title": "Optimizers and learning rates", "icon": "tune", "description": "Momentum, Adam and its relatives, and learning rates that change during training." },
            { "slug": "deep-networks", "title": "Deep networks", "icon": "stacks", "description": "Many layers: initialization, normalization and residual connections, which let them train." }
        ]
    },
    {
        "group": "Advanced",
        "id": "advanced",
        "open": true,
        "description": "The networks behind image recognition, language models and image generators, and taking a model to where it runs.",
        "pages": [
            { "slug": "images", "title": "Images: convolutional networks", "icon": "image", "description": "Convolutions and pooling: layers that look at a picture piece by piece." },
            { "slug": "sequences", "title": "Sequences: text and time", "icon": "notes", "description": "Embeddings, recurrent layers and masks, for words, letters and measurements in order." },
            { "slug": "attention", "title": "Attention and Transformers", "icon": "center_focus_strong", "description": "Attention, which lets every position of a sequence look at every other, and the Transformer built from it." },
            { "slug": "generative-models", "title": "Generative models", "icon": "auto_awesome", "description": "Networks that make new data: predicting the next letter, and diffusion, which turns noise into pictures." },
            { "slug": "deploying", "title": "From training to use", "icon": "rocket_launch", "description": "Saving, loading and exporting a model, making it smaller, and running it on the hardware there is." }
        ]
    }
];

/**
 * A book's pages, each followed by its subpages, in reading order: { path, title, icon,
 * description, group, parent }, where `path` names its file and address ("ops", "ops/arithmetic")
 * and `parent` is its page's entry, or null.
 */
function pagesOf(book) {
    return book.flatMap(({ group, pages }) => pages.flatMap((page) => {
        const entry = { "path": page.slug, "title": page.title, "icon": page.icon, "description": page.description ?? null, group, "parent": null };
        const children = (page.pages ?? []).map((child) => ({ "path": `${page.slug}/${child.slug}`, "title": child.title, "icon": child.icon ?? null, "description": null, group, "parent": entry }));
        return [entry, ...children];
    }));
}

/** Every page of the documentation, and of the lessons (pagesOf). */
export const DOC_PAGES = pagesOf(DOCS);
export const LESSON_PAGES = pagesOf(LESSONS);
