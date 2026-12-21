// The problems of the network builder (builder.js): points in a square from -6 to 6 on both sides,
// each with a value from -1 to 1. In a problem of two colours a point's value is -1 (orange) or 1
// (blue), and the network says which; in one of numbers it may be anything between, and the
// network says how much. Also the inputs a network may get, each made from a point's two places.

/** Half the side of the square that the points lie in. */
export const SIDE = 6;

/** Random numbers from 0 to 1 that a seed repeats. */
export function randomFrom(seed) {
    return () => {
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

const colors = (title, point) => ({ title, "kind": "colors", point });
const numbers = (title, value) => ({ title, "kind": "numbers", "point": (_, random) => {
    const [x, y] = [10 * random() - 5, 10 * random() - 5];
    return { x, y, "value": value(x, y) };
} });
// A normally distributed number.
const normal = (random) => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

/** The problems: a point each time `point(index, random)` is called, before the noise. */
export const PROBLEMS = {
    "groups": colors("Two groups", (index, random) => {
        const value = index % 2 === 0 ? 1 : -1;
        return { "x": 2.2 * value + 0.9 * normal(random), "y": 2.2 * value + 0.9 * normal(random), value };
    }),
    "circle": colors("Circle", (index, random) => {
        const value = index % 2 === 0 ? 1 : -1;
        const radius = value > 0 ? 2.4 * Math.sqrt(random()) : 3.6 + 1.6 * random();
        const angle = 2 * Math.PI * random();
        return { "x": radius * Math.cos(angle), "y": radius * Math.sin(angle), value };
    }),
    "corners": colors("Four corners", (_, random) => {
        // A gap along both axes.
        const [x, y] = [random, random].map((next) => {
            const place = 10 * next() - 5;
            return place + (place < 0 ? -0.3 : 0.3);
        });
        return { x, y, "value": x * y >= 0 ? 1 : -1 };
    }),
    "spiral": colors("Spiral", (index, random) => {
        const value = index % 2 === 0 ? 1 : -1;
        const way = random();
        const angle = 1.75 * way * 2 * Math.PI + (value > 0 ? 0 : Math.PI);
        return { "x": 5 * way * Math.sin(angle), "y": 5 * way * Math.cos(angle), value };
    }),
    "slope": numbers("A slope", (x, y) => (x + y) / 10),
    "hills": numbers("Hills", (x, y) => Math.exp(-((x - 2) ** 2 + (y - 2) ** 2) / 5) - Math.exp(-((x + 2) ** 2 + (y + 2) ** 2) / 5)),
    "own": colors("Your own", null)
};

/**
 * `count` points of a problem from a seed. `noise` from 0 to 1 moves each by up to so many
 * tenths of the square's side: 0.5 by up to 1.5 each way.
 */
export function pointsOf(name, { noise = 0, count = 300, seed = 1 } = {}) {
    const { point } = PROBLEMS[name];
    const random = randomFrom(seed);
    const inside = (place) => Math.min(SIDE, Math.max(-SIDE, place));
    return Array.from({ "length": count }, (_, index) => {
        const { x, y, value } = point(index, random);
        const moved = [x, y].map((place) => inside(place + 3 * noise * (2 * random() - 1)));
        return { "x": moved[0], "y": moved[1], value };
    });
}

/** The points in two parts at random, the same on every call: [for training, for testing]. */
export function partsOf(points, share) {
    const random = randomFrom(7);
    const shuffled = points.map((point) => [random(), point]).sort(([a], [b]) => a - b).map(([, point]) => point);
    const count = Math.max(1, Math.round(share * points.length));
    return [shuffled.slice(0, count), shuffled.slice(count)];
}

/** What a network may get of a point, by name: how it is written, and how it is calculated. */
export const INPUTS = {
    "x1": { "text": "x₁", "says": "the place from left to right", "of": (x) => x },
    "x2": { "text": "x₂", "says": "the place from bottom to top", "of": (_, y) => y },
    "x1x1": { "text": "x₁²", "says": "x₁ times itself", "of": (x) => x * x },
    "x2x2": { "text": "x₂²", "says": "x₂ times itself", "of": (_, y) => y * y },
    "x1x2": { "text": "x₁x₂", "says": "x₁ times x₂", "of": (x, y) => x * y },
    "sin1": { "text": "sin x₁", "says": "a wave from left to right", "of": (x) => Math.sin(x) },
    "sin2": { "text": "sin x₂", "says": "a wave from bottom to top", "of": (_, y) => Math.sin(y) }
};

/** The inputs `names` of points: a column of numbers for each. */
export const columnsOf = (points, names) => names.map((name) => Float64Array.from(points, ({ x, y }) => INPUTS[name].of(x, y)));
