// The service worker: keeps the site for offline use. On install it saves every file in PRECACHE;
// afterwards the site's own files come from the network first (so that a change shows at once)
// and from the saved copy when the network fails, and the files that do not change under their
// name (vendor/, icons/) come from the saved copy first. Navigations offline get the shell,
// index.html, which shows any saved page.
//
// Raise VERSION when vendor/, icons/ or demos/ change: the new worker then replaces the saved
// copies. The demos' heavy files, the library (lib/) and their data and weights (demos/), are not
// in PRECACHE, which every visitor downloads: they are saved when a demo first fetches them,
// demos/ to be read from the saved copy first, lib/ from the network first, as the site's own.
//
// Every file the site needs offline is in PRECACHE; tests/website/website.test.js checks that each one
// exists and that none of pages/, js/, css/ and icons/ is missing. Keep the list plain strings in
// double quotes: the test reads it.

const VERSION = "2";
const CACHE = `gradweaver-site-${VERSION}`;

const PRECACHE = [
    "./",
    "index.html",
    "manifest.webmanifest",
    "css/palette.css",
    "css/site.css",
    "css/docs.css",
    "css/content.css",
    "css/demos.css",
    "css/live.css",
    "css/speed.css",
    "css/learn.css",
    "css/art.css",
    "css/tools.css",
    "js/app.js",
    "js/animations/attention.js",
    "js/animations/augment.js",
    "js/animations/average.js",
    "js/animations/cleaning.js",
    "js/animations/convolution.js",
    "js/animations/descent.js",
    "js/animations/draw.js",
    "js/animations/dropout.js",
    "js/animations/hinges.js",
    "js/animations/index.js",
    "js/animations/line.js",
    "js/animations/neighbours.js",
    "js/animations/noise.js",
    "js/animations/player.js",
    "js/animations/points.js",
    "js/animations/recurrent.js",
    "js/animations/ring.js",
    "js/animations/scratch.js",
    "js/animations/softmax.js",
    "js/animations/split.js",
    "js/animations/table.js",
    "js/animations/temperature.js",
    "js/animations/tokens.js",
    "js/animations/valley.js",
    "js/art.js",
    "js/code.js",
    "js/gate.js",
    "js/lessons.js",
    "js/navigation.js",
    "js/news.js",
    "js/notify.js",
    "js/pages.js",
    "js/posts.js",
    "js/router.js",
    "js/routes.js",
    "js/theme.js",
    "js/demos/builder.js",
    "js/demos/builder-layout.js",
    "js/demos/builder-model.js",
    "js/demos/builder-problems.js",
    "js/demos/builder-view.js",
    "js/demos/classifier.js",
    "js/demos/clothing.js",
    "js/demos/data.js",
    "js/demos/diffusion.js",
    "js/demos/digits.js",
    "js/demos/drafts.js",
    "js/demos/drawing.js",
    "js/demos/fit-line.js",
    "js/demos/fit-line-model.js",
    "js/demos/generate.js",
    "js/demos/index.js",
    "js/demos/library.js",
    "js/demos/live.js",
    "js/demos/networks.js",
    "js/demos/pictures.js",
    "js/demos/speed.js",
    "js/demos/speed-cdn.js",
    "js/demos/speed-libraries.js",
    "js/demos/speed-onnx.js",
    "js/demos/speed-results.js",
    "js/demos/speed-runs.js",
    "js/shelves.js",
    "js/tools/index.js",
    "js/tools/playground.js",
    "js/tools/playground-worker.js",
    "js/tools/runner.js",
    "js/tools/snippets.js",
    "pages/home.html",
    "pages/not-found.html",
    "pages/demos.html",
    "pages/tools.html",
    "pages/learn/about-this-site.html",
    "pages/learn/what-is-ai.html",
    "pages/learn/where-to-start.html",
    "pages/learn/data.html",
    "pages/learn/getting-data.html",
    "pages/learn/cleaning-data.html",
    "pages/learn/exploring-data.html",
    "pages/learn/data-habits.html",
    "pages/learn/flat-prices.html",
    "pages/learn/flat-prices/clean.html",
    "pages/learn/flat-prices/explore.html",
    "pages/learn/flat-prices/train.html",
    "pages/learn/what-is-machine-learning.html",
    "pages/learn/first-model.html",
    "pages/learn/learning.html",
    "pages/learn/neural-networks.html",
    "pages/learn/network-from-scratch.html",
    "pages/learn/classification.html",
    "pages/learn/generalization.html",
    "pages/learn/validation.html",
    "pages/learn/regularization.html",
    "pages/learn/optimizers.html",
    "pages/learn/deep-networks.html",
    "pages/learn/deploying.html",
    "pages/learn/images.html",
    "pages/learn/shapes.html",
    "pages/learn/shapes/draw.html",
    "pages/learn/shapes/train.html",
    "pages/learn/shapes/mistakes.html",
    "pages/learn/sequences.html",
    "pages/learn/attention.html",
    "pages/learn/writing-text.html",
    "pages/learn/reviews.html",
    "pages/learn/reviews/words.html",
    "pages/learn/reviews/train.html",
    "pages/learn/reviews/try.html",
    "pages/learn/diffusion.html",
    "pages/learn/ring.html",
    "pages/learn/ring/noise.html",
    "pages/learn/ring/train.html",
    "pages/learn/ring/create.html",
    "pages/news.html",
    "pages/news/gradweaver-0-1-0.html",
    "pages/news/gradweaver-0-2-0.html",
    "pages/docs/getting-started.html",
    "pages/docs/models.html",
    "pages/docs/data.html",
    "pages/docs/backends.html",
    "pages/docs/custom.html",
    "pages/docs/tensor-ops.html",
    "pages/docs/saving.html",
    "pages/docs/generation.html",
    "pages/docs/training.html",
    "pages/docs/inference.html",
    "pages/docs/comparison.html",
    "pages/docs/formats.html",
    "pages/docs/export.html",
    "pages/docs/export/pytorch.html",
    "pages/docs/export/onnx.html",
    "pages/docs/export/tensorflow.html",
    "pages/docs/import.html",
    "pages/docs/import/pytorch.html",
    "pages/docs/import/onnx.html",
    "pages/docs/import/tensorflow.html",
    "pages/docs/api.html",
    "pages/docs/layers.html",
    "pages/docs/layers/core.html",
    "pages/docs/layers/activation.html",
    "pages/docs/layers/convolution.html",
    "pages/docs/layers/normalization.html",
    "pages/docs/layers/resizing.html",
    "pages/docs/layers/sequences.html",
    "pages/docs/losses.html",
    "pages/docs/metrics.html",
    "pages/docs/optimizers.html",
    "pages/docs/initializers.html",
    "pages/docs/regularizers.html",
    "pages/docs/ops.html",
    "pages/docs/ops/values.html",
    "pages/docs/ops/arithmetic.html",
    "pages/docs/ops/functions.html",
    "pages/docs/ops/comparisons.html",
    "pages/docs/ops/activations.html",
    "pages/docs/ops/products.html",
    "pages/docs/ops/reductions.html",
    "pages/docs/ops/attention.html",
    "icons/icon.svg",
    "icons/icon-192.png",
    "icons/icon-512.png",
    "icons/icon-maskable-512.png",
    "icons/apple-touch-icon.png",
    "vendor/beercss/beer.min.css",
    "vendor/beercss/beer.min.js",
    "vendor/beercss/material-symbols-outlined.woff2",
    "vendor/beercss/material-symbols-subset.woff2",
    "vendor/material-dynamic-colors/material-dynamic-colors.min.js"
];

// demos/data/ and demos/models/, not js/demos/, whose modules are the site's own files.
const UNCHANGING = /\/(vendor|icons)\/|\/demos\/(data|models)\//;

self.addEventListener("install", (event) => {
    // "reload": past the browser's HTTP cache, so that the saved copies are the server's.
    event.waitUntil(caches.open(CACHE)
        .then((cache) => cache.addAll(PRECACHE.map((path) => new Request(path, { "cache": "reload" }))))
        .then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
    event.waitUntil(caches.keys()
        .then((keys) => Promise.all(keys.filter((key) => key.startsWith("gradweaver-site-") && key !== CACHE).map((key) => caches.delete(key))))
        .then(() => self.clients.claim()));
});

async function networkFirst(request) {
    const cache = await caches.open(CACHE);
    try {
        // Asked of the server each time, past the browser's HTTP cache (which a host may let keep a
        // file for minutes, and which Firefox uses as it is for a page it restores); a navigation's
        // request cannot be changed, and the browser asks for the page itself anyway.
        const response = await fetch(request.mode === "navigate" ? request : new Request(request, { "cache": "no-cache" }));
        if (response.ok && response.type === "basic") {
            await cache.put(request, response.clone());
        }
        return response;
    } catch (error) {
        const saved = await cache.match(request, { "ignoreSearch": true })
            ?? (request.mode === "navigate" ? await cache.match("./") : undefined);
        if (saved === undefined) {
            throw error;
        }
        return saved;
    }
}

async function savedFirst(request) {
    const cache = await caches.open(CACHE);
    const saved = await cache.match(request, { "ignoreSearch": true });
    if (saved !== undefined) {
        return saved;
    }
    const response = await fetch(request);
    if (response.ok && response.type === "basic") {
        await cache.put(request, response.clone());
    }
    return response;
}

self.addEventListener("fetch", (event) => {
    const request = event.request;
    const url = new URL(request.url);
    // Only the site's own files: other hosts (the fonts' CDN fallback) go to the network.
    if (request.method !== "GET" || url.origin !== self.location.origin) {
        return;
    }
    event.respondWith(UNCHANGING.test(url.pathname) ? savedFirst(request) : networkFirst(request));
});
