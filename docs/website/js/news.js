// The news: release notes (what landed in the library), articles (how something in it works, and
// why) and announcements (the project and its website). Newest first; the News page (#/news)
// lists them from this list, and the home page shows the first few. A post's page is
// #/news/<slug>, its file pages/news/<slug>.html, which sw.js lists for offline use
// (tests/website.test.js checks both, and the order). The library has no numbered releases yet:
// release notes name what reached the repository, on the day it did.

export const KINDS = {
    "release": { "title": "Release notes", "icon": "new_releases" },
    "article": { "title": "Article", "icon": "article" },
    "announcement": { "title": "Announcement", "icon": "campaign" }
};

export const NEWS = [
    {
        "slug": "gpu-conformance",
        "title": "Every op checked on every backend: what the GPUs got wrong at the edges",
        "date": "2026-12-08",
        "kind": "release",
        "summary": "The conformance sweep ran on \"wasm\", \"webgpu\", \"webgl2\" and \"webgl\", in Chromium, Firefox and WebKit. Fixed on the GPUs: sin and cos of large numbers, NaN and the infinities through exp, log, pow, softmax and sigmoid, the remainder of floats, and relu of -0 and NaN in Firefox and WebKit; on the CPU, codebook reductions on several threads."
    },
    {
        "slug": "declared-features",
        "title": "A model's float dtype, the dtypes of kernels, and models of older op versions",
        "date": "2026-12-08",
        "kind": "release",
        "summary": "The compile option precision gives a model a narrower float dtype; kernels declare what they store, calculate and sum in, and a float32 kernel runs bfloat16 and FP8 on the CPU; models saved with an older version of an op load with it upgraded."
    },
    {
        "slug": "initializers",
        "title": "Keras's initializers, and the choices of training side by side",
        "date": "2026-12-08",
        "kind": "release",
        "summary": "Constant, RandomNormal, TruncatedNormal, VarianceScaling and its presets, and Identity; and a tutorial that trains one network with each optimizer, schedule, loss and initializer it compares. The plan of optimizers, losses and initializers is done."
    },
    {
        "slug": "learn-and-news",
        "title": "Lessons in machine learning, and this news page",
        "date": "2026-12-08",
        "kind": "announcement",
        "summary": "The website has a Learn section: fifteen lessons from what machine learning is to Transformers and diffusion, each with programs to run; and a News page for release notes, articles and announcements."
    },
    {
        "slug": "optimizers-and-losses",
        "title": "Seven more optimizers, learning-rate schedules and sixteen more losses",
        "date": "2026-12-08",
        "kind": "release",
        "summary": "SGD, RMSprop, Adagrad, Adadelta, Adamax, Nadam and Lion beside Adam and AdamW; weight decay and clipping on each; six learning-rate schedules; and losses for regression, classification and segmentation."
    },
    {
        "slug": "same-numbers",
        "title": "The same numbers every time",
        "date": "2026-12-08",
        "kind": "article",
        "summary": "How GradWeaver's CPU backends give equal results, bit for bit, on every run, with any number of threads, in JavaScript and in WebAssembly, and why that matters."
    },
    {
        "slug": "ops-and-layers",
        "title": "Recurrent layers, attention layers and convolutions in every dimension",
        "date": "2026-12-08",
        "kind": "release",
        "summary": "The plan of the missing ops and layers is done: SimpleRNN, LSTM and GRU, three attention layers, convolutions of sequences and volumes, resampling: 58 new layers and 61 new ops."
    },
    {
        "slug": "demos",
        "title": "Demos that run in the page",
        "date": "2026-12-07",
        "kind": "announcement",
        "summary": "Networks that read handwritten digits, sort photos of clothing and draw clothing from noise, running in the browser on the GPU or the CPU."
    },
    {
        "slug": "integer-weights",
        "title": "Weights in int8 and int4",
        "date": "2026-12-06",
        "kind": "release",
        "summary": "Model files about four and seven times smaller, weights trained through their rounding, and precision plans that pick the narrowest type that keeps the accuracy."
    },
    {
        "slug": "website",
        "title": "A website for GradWeaver",
        "date": "2026-12-06",
        "kind": "announcement",
        "summary": "An introduction, the documentation and the reference in one place, which works offline and installs as an app."
    },
    {
        "slug": "tensors-on-resources",
        "title": "Tensors on the GPU, pictures in, and the application's own device",
        "date": "2026-12-03",
        "kind": "release",
        "summary": "A tensor can live on a GPU and stay there between predictions; images, video frames and buffers go in and out without a copy through the CPU."
    },
    {
        "slug": "webgl",
        "title": "WebGL 2 and WebGL 1 backends",
        "date": "2026-12-02",
        "kind": "release",
        "summary": "Two GPU backends for browsers without WebGPU: \"webgl2\" and \"webgl\", which run every dtype on the GPU, and the work that made them faster."
    },
    {
        "slug": "several-devices",
        "title": "Several devices, another instance's device, plugins and narrower floats",
        "date": "2026-12-01",
        "kind": "release",
        "summary": "A model trains on several resources at once, or on one of another GradWeaver instance; plugins add ops and kernels; and weights can be float16, bfloat16 or FP8."
    },
    {
        "slug": "webassembly",
        "title": "A WebAssembly backend, and the CPU on several threads",
        "date": "2026-11-30",
        "kind": "release",
        "summary": "\"wasm\" runs the heavy kernels in WebAssembly SIMD with the same results as \"js\", and both CPU backends share their work among threads."
    },
    {
        "slug": "beginning",
        "title": "GradWeaver begins",
        "date": "2026-11-27",
        "kind": "announcement",
        "summary": "A neural network library for JavaScript whose models run on any hardware: what it is for, and how it is built."
    }
];

/** A post's date as words: "8 December 2026". */
export function dateOf(post) {
    return new Date(`${post.date}T00:00:00Z`).toLocaleDateString("en-GB", { "day": "numeric", "month": "long", "year": "numeric", "timeZone": "UTC" });
}
