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
            { "slug": "tensor-ops", "title": "Ops on tensors", "icon": "calculate" },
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
                    { "slug": "attention", "title": "Attention, recurrence and quantization" }
                ]
            }
        ]
    }
];

// The lessons, a group per topic, each lesson with a line that says what it teaches. A project is a
// lesson with sessions, its `pages`: its page lists them to choose from. #/learn is the first
// lesson, and #/learn/<id of a group> the group's first, so a lesson's slug is never a group's id.
// Only the introduction is unfolded at first, where a new reader starts.
export const LESSONS = [
    {
        "group": "Introduction",
        "id": "introduction",
        "open": true,
        "pages": [
            { "slug": "about-this-site", "title": "What this site is for", "icon": "waving_hand", "description": "A free and easy way for everybody to learn and build AI. What the goal is, and what you find here." },
            { "slug": "what-is-ai", "title": "What AI is", "icon": "account_tree", "description": "AI, machine learning, deep learning, LLM: one picture that shows how the words fit together." },
            { "slug": "where-to-start", "title": "Where to start", "icon": "signpost", "description": "Find the right first lesson for you, and learn how to run the programs in your browser." }
        ]
    },
    {
        "group": "Data managing",
        "id": "data-managing",
        "pages": [
            { "slug": "data", "title": "Data as numbers", "icon": "data_array", "description": "Tensors, shapes, features and labels, and why data is split into training and test sets." },
            { "slug": "getting-data", "title": "Getting data", "icon": "download", "description": "Where data comes from, how a program downloads it, and how a text file becomes a table." },
            { "slug": "cleaning-data", "title": "Filtering and cleaning", "icon": "filter_alt", "description": "Missing values, copies and impossible numbers: how to find them, and what to do with them." },
            { "slug": "exploring-data", "title": "Looking at data", "icon": "bar_chart", "description": "Averages, spread, a chart and a comparison of two columns, before any model is trained." },
            { "slug": "data-habits", "title": "Good habits with data", "icon": "checklist", "description": "The mistakes that make a model look better than it is, and the habits that prevent them." },
            {
                "slug": "flat-prices",
                "title": "Project: flat prices",
                "icon": "home_work",
                "description": "From a messy file of flats to a model that guesses a price.",
                "pages": [
                    { "slug": "clean", "title": "Clean the file", "icon": "cleaning_services", "description": "Read the file, and keep only the rows that can be trusted." },
                    { "slug": "explore", "title": "Look for patterns", "icon": "query_stats", "description": "Find out what makes a flat expensive, before training." },
                    { "slug": "train", "title": "Train and guess", "icon": "model_training", "description": "Train a small network, compare it with a simple guess, and ask it for a price." }
                ]
            }
        ]
    },
    {
        "group": "Basics",
        "id": "basics",
        "pages": [
            { "slug": "what-is-machine-learning", "title": "What machine learning is", "icon": "lightbulb", "description": "Programs that learn a rule from examples instead of being told it, and the words for the parts." },
            { "slug": "first-model", "title": "A first model: fitting a line", "icon": "show_chart", "description": "The smallest model there is, one weight and one bias, trained on points with GradWeaver." },
            { "slug": "learning", "title": "How a model learns", "icon": "trending_down", "description": "Loss, gradients and gradient descent, written out by hand, then the learning rate, batches and epochs." },
            { "slug": "neural-networks", "title": "Neural networks", "icon": "hub", "description": "Neurons, layers and activations, and why a network with a hidden layer can learn a curve that a line cannot." },
            { "slug": "network-from-scratch", "title": "A network from scratch", "icon": "construction", "description": "A whole neural network in plain JavaScript, with no library, so that nothing stays hidden." },
            { "slug": "classification", "title": "Classification", "icon": "category", "description": "Choosing one of several classes: scores, softmax, cross-entropy and accuracy." }
        ]
    },
    {
        "group": "Intermediate",
        "id": "intermediate",
        "pages": [
            { "slug": "generalization", "title": "Overfitting and generalization", "icon": "query_stats", "description": "Learning the examples by heart instead of the rule, how validation shows it, and stopping early." },
            { "slug": "validation", "title": "Validation in depth", "icon": "fact_check", "description": "Too simple, just right or too complicated: how to choose fairly, also when there is little data." },
            { "slug": "regularization", "title": "Regularization", "icon": "blur_on", "description": "Dropout, weight decay, noise and label smoothing: ways to make a network learn the rule." },
            { "slug": "optimizers", "title": "Optimizers and learning rates", "icon": "tune", "description": "Momentum, Adam and its relatives, and learning rates that change during training." },
            { "slug": "deep-networks", "title": "Deep networks", "icon": "stacks", "description": "Many layers: initialization, normalization and residual connections, which let them train." },
            { "slug": "deploying", "title": "From training to use", "icon": "rocket_launch", "description": "Saving, loading and exporting a model, making it smaller, and running it on the hardware there is." }
        ]
    },
    {
        "group": "Computer vision",
        "id": "computer-vision",
        "pages": [
            { "slug": "images", "title": "Images: convolutional networks", "icon": "image", "description": "Convolutions and pooling: layers that look at a picture piece by piece." },
            {
                "slug": "shapes",
                "title": "Project: naming shapes",
                "icon": "interests",
                "description": "A network that tells circles, squares and triangles apart.",
                "pages": [
                    { "slug": "draw", "title": "Draw the pictures", "icon": "draw", "description": "Make pictures to learn from, each a little different." },
                    { "slug": "train", "title": "Train the network", "icon": "model_training", "description": "Build a small convolutional network, and watch it learn." },
                    { "slug": "mistakes", "title": "Study the mistakes", "icon": "troubleshoot", "description": "See which shapes it mixes up, and make it better with more kinds of pictures." }
                ]
            }
        ]
    },
    {
        "group": "Language (NLP)",
        "id": "nlp",
        "pages": [
            { "slug": "sequences", "title": "Sequences: text and time", "icon": "notes", "description": "Embeddings, recurrent layers and masks, for words, letters and measurements in order." },
            { "slug": "attention", "title": "Attention and Transformers", "icon": "center_focus_strong", "description": "Attention, which lets every position of a sequence look at every other, and the Transformer built from it." },
            { "slug": "writing-text", "title": "Writing text", "icon": "edit_note", "description": "A model that writes, one letter at a time, and the temperature that makes it careful or wild." },
            {
                "slug": "reviews",
                "title": "Project: good or bad review?",
                "icon": "reviews",
                "description": "A network that reads a film review and says whether the writer liked the film.",
                "pages": [
                    { "slug": "words", "title": "From words to numbers", "icon": "tag", "description": "Cut the reviews into words, count them, and give each a number." },
                    { "slug": "train", "title": "Train the network", "icon": "model_training", "description": "Learn from the reviews which words are kind and which are not." },
                    { "slug": "try", "title": "Try your own sentences", "icon": "rate_review", "description": "Ask it about new sentences, and find out what it cannot understand." }
                ]
            }
        ]
    },
    {
        "group": "Diffusion",
        "id": "diffusion-models",
        "pages": [
            { "slug": "diffusion", "title": "Pictures out of noise", "icon": "auto_awesome", "description": "How image generators work: add noise until nothing is left, then learn the way back." },
            {
                "slug": "ring",
                "title": "Project: a ring from noise",
                "icon": "motion_blur",
                "description": "A whole diffusion model, small enough to train in your browser.",
                "pages": [
                    { "slug": "noise", "title": "Add the noise", "icon": "grain", "description": "Turn a ring of points into a cloud, step by step." },
                    { "slug": "train", "title": "Learn to see the noise", "icon": "model_training", "description": "Train a network to say which part of a point is noise." },
                    { "slug": "create", "title": "Make new points", "icon": "scatter_plot", "description": "Start from pure noise, and let the network turn it into a ring." }
                ]
            }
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
        const children = (page.pages ?? []).map((child) => ({ "path": `${page.slug}/${child.slug}`, "title": child.title, "icon": child.icon ?? null, "description": child.description ?? null, group, "parent": entry }));
        return [entry, ...children];
    }));
}

/** Every page of the documentation, and of the lessons (pagesOf). */
export const DOC_PAGES = pagesOf(DOCS);
export const LESSON_PAGES = pagesOf(LESSONS);
