// The demo that every platform example runs: a small network learns which points of a square
// lie inside a circle. This file is the same on every platform. Only two things differ, and
// the platform examples show them: how GradWeaver is loaded, and which backend it runs on.
//
// It gets the library as an argument (`gw`) instead of importing it, so that each platform can
// load it its own way: `import`, `require()`, an import map, or a path inside a worker.

// Points closer than this to the centre are "inside".
const RADIUS = 0.6;
// The map that trainCircle() returns has GRID x GRID points.
export const GRID = 21;

// A small random number generator with a seed (mulberry32), so that the points are the same
// on every run and every platform.
function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function randomPoints(count, seed) {
    const next = randomNumbers(seed);
    return Array.from({ "length": count }, () => [next() * 2 - 1, next() * 2 - 1]);
}

/** @param {number[]} point */
const isInside = ([x, y]) => x * x + y * y < RADIUS * RADIUS;

/** @typedef {typeof import("gradweaver").default} GradWeaver */

// The network's answer for many points at once: one number per point, near 1 for "inside".
// (Tensors are freed with dispose() here, not with a "using" declaration, because not every
// browser understands "using" yet.)
/**
 * @param {GradWeaver} gw
 * @param {import("gradweaver").model.Model} model
 * @param {number[][]} points
 */
async function predictPoints(gw, model, points) {
    // Inputs to predict() include the batch dimension: [number of points, 2].
    const batch = new gw.data.Tensor(points.flat(), [points.length, 2]);
    try {
        const answers = await model.predict(batch);
        try {
            return Array.from(await answers.data());
        } finally {
            answers.dispose();
        }
    } finally {
        batch.dispose();
    }
}

/**
 * Trains the network on a resource and measures it.
 * - gw:       the GradWeaver library
 * - resource: the id of the resource to train on, from gw.backend.addResource()
 * - epochs:   default 30
 * - onEpoch(epoch, loss): called after every epoch
 * Resolves to:
 * - accuracy: the share of new points (not used in training) the network puts on the right side
 * - map:      the network's answer on a GRID x GRID grid over the square, row by row from the
 *             top: numbers near 1 inside the circle and near 0 outside
 * - seconds:  how long training took
 *
 * @param {GradWeaver} gw
 * @param {{ resource: string, epochs?: number, onEpoch?: (epoch: number, loss: number) => void }} options
 * @returns {Promise<{ accuracy: number, map: number[][], seconds: number }>}
 */
export async function trainCircle(gw, { resource, epochs = 30, onEpoch = () => {} }) {
    // The network: 2 numbers in (a point), 1 number out (inside or not).
    const input = new gw.layers.Input({ "shape": [2] });
    const first = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(input);
    const second = new gw.layers.Dense({ "units": 16, "activation": "relu" }).connect(first);
    const output = new gw.layers.Dense({ "units": 1 }).connect(second);

    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }),
        "resources": [resource]
    });

    try {
        // Each definition is a point; the loader turns it into one sample.
        const dataset = new gw.data.Dataset(async (point) => ({
            "x": new gw.data.Tensor(point, [2]),
            "y": new gw.data.Tensor([isInside(point) ? 1 : 0], [1])
        }), { "batch": 32, "shuffle": true });
        dataset.add(...randomPoints(600, 1));

        const start = performance.now();
        await model.fit(dataset, {
            epochs,
            "callbacks": {
                "onEpochEnd": (epoch, logs) => onEpoch(epoch, logs.losses.train[0])
            }
        });
        const seconds = (performance.now() - start) / 1000;

        const tests = randomPoints(500, 2);
        const answers = await predictPoints(gw, model, tests);
        const right = tests.filter((point, index) => (answers[index] > 0.5) === isInside(point)).length;

        const grid = [];
        for (let row = 0; row < GRID; row++) {
            for (let column = 0; column < GRID; column++) {
                grid.push([column / (GRID - 1) * 2 - 1, 1 - row / (GRID - 1) * 2]);
            }
        }
        const values = await predictPoints(gw, model, grid);
        const map = Array.from({ "length": GRID }, (_, row) => values.slice(row * GRID, (row + 1) * GRID));

        return { "accuracy": right / tests.length, map, seconds };
    } finally {
        // Frees the model's memory on its resource, also if something above failed.
        await model.dispose();
    }
}

// The map as text, for a terminal: "#" where the network says "inside".
export function mapAsText(map) {
    return map.map((row) => row.map((value) => (value > 0.5 ? "##" : "..")).join("")).join("\n");
}
