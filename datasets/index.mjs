// The datasets, ready to use. Each loader reads its dataset from datasets/downloads/, checks
// the files against their hashes, and downloads what is missing (pass { download: false } to
// get an error instead). They return plain arrays and typed arrays, not tensors, so that tests,
// benchmarks and examples can use them with whichever copy of GradWeaver they load.
//
// The kinds of result:
// - A table (iris, penguins, wine, breast-cancer, california-housing): { columns, rows }, one
//   object per row with a value per column: a number, a string, or null where the value is
//   missing.
// - Images (digits, mnist, fashion-mnist, cifar10, cifar100): { shape, maxValue, classes, train,
//   test }. `shape` is the shape of one image: [height, width] for grey images, [height, width,
//   3] for colour ones (channels last: each pixel's red, green and blue next to each other, the
//   pixels row by row). Pixels go from 0 to maxValue.
//   train and test are { images, labels, count }: `images` holds the pixels of one image after
//   the other, `labels` the class of each image (both Uint8Array).
// - A series (beijing-pm25): a table, hour by hour; see series.mjs.
// - A graph (cora): its nodes' features and classes, its edges; see graphs.mjs.
// - The census's table (adult), see census.mjs; ratings (movielens-100k), see ratings.mjs.
// - Text (sms-spam, tiny-shakespeare): see their loaders; pairs for translation (eng-fra), see
//   translation.mjs.
// - Images whose pixels nothing here decodes (oxford-pets): their lists, see pets.mjs.
// - A tokenizer's files (gpt2-tokenizer, clip-tokenizer, bert-tokenizer): see tokenizers.mjs.
// - A published model's weights (gpt2, mobilenet-v3-small, efficientnet-b0, convnext-tiny, deit-tiny, bert-mini,
//   smollm-135m): see weights.mjs.

import { fileBytes, isDownloaded } from "./files.mjs";
import { loadOxfordPets } from "./pets.mjs";
import { gunzip, readIdx, readRows, readTar, readZip, tableOf, textOf } from "./readers.mjs";
import { loadAdult } from "./census.mjs";
import { loadCora } from "./graphs.mjs";
import { loadMovielens100k } from "./ratings.mjs";
import { loadEngFra } from "./translation.mjs";
import { loadBeijingPm25 } from "./series.mjs";
import { DATASETS } from "./sources.mjs";
import { loadBertTokenizer, loadClipTokenizer, loadGpt2Tokenizer } from "./tokenizers.mjs";
import { loadBertMiniWeights, loadConvnextTinyWeights, loadDeitTinyWeights, loadEfficientnetB0Weights, loadGpt2Weights, loadMobilenetV3SmallWeights, loadSmollmWeights } from "./weights.mjs";

export { DATASETS, isDownloaded, loadAdult, loadBeijingPm25, loadCora, loadEngFra, loadMovielens100k, loadOxfordPets, loadBertMiniWeights, loadBertTokenizer, loadClipTokenizer, loadConvnextTinyWeights, loadDeitTinyWeights, loadEfficientnetB0Weights, loadGpt2Tokenizer, loadGpt2Weights, loadMobilenetV3SmallWeights, loadSmollmWeights };

// --- Tables -----------------------------------------------------------------------------------

const table = tableOf;

/** 150 flowers: sepal_length, sepal_width, petal_length, petal_width (cm), species. */
export async function loadIris(options) {
    const text = textOf(await fileBytes("iris", "iris.data", options));
    return table(["sepal_length", "sepal_width", "petal_length", "petal_width", "species"], readRows(text));
}

/**
 * 344 penguins: species, island, bill_length_mm, bill_depth_mm, flipper_length_mm,
 * body_mass_g, sex, year. Missing values are null.
 */
export async function loadPenguins(options) {
    const [columns, ...rows] = readRows(textOf(await fileBytes("penguins", "penguins.csv", options)));
    return table(columns, rows);
}

/** 178 wines: the cultivar (1, 2 or 3) and 13 chemical measurements. */
export async function loadWine(options) {
    const columns = ["cultivar", "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue", "od280_od315", "proline"];
    return table(columns, readRows(textOf(await fileBytes("wine", "wine.data", options))));
}

/**
 * 569 breast masses: id, diagnosis ("M" malignant or "B" benign), and ten measurements of the
 * cell nuclei, each as the mean, the standard error ("_se") and the worst value.
 */
export async function loadBreastCancer(options) {
    const nucleus = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension"];
    const columns = ["id", "diagnosis", ...["mean", "se", "worst"].flatMap((kind) => nucleus.map((name) => `${name}_${kind}`))];
    return table(columns, readRows(textOf(await fileBytes("breast-cancer", "wdbc.data", options))));
}

/**
 * 20,640 districts of California: longitude, latitude, housing_median_age, total_rooms,
 * total_bedrooms, population, households, median_income (in tens of thousands of dollars), and
 * median_house_value (in dollars).
 */
export async function loadCaliforniaHousing(options) {
    const files = readTar(gunzip(await fileBytes("california-housing", "cal_housing.tgz", options)));
    const data = files.get("CaliforniaHousing/cal_housing.data");
    if (!data) {
        throw new Error("The California Housing archive has no cal_housing.data.");
    }
    const columns = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income", "median_house_value"];
    return table(columns, readRows(textOf(data)));
}

// --- Images -----------------------------------------------------------------------------------

const DIGIT_CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

async function idxPart(name, imagesFile, labelsFile, options) {
    const images = readIdx(gunzip(await fileBytes(name, imagesFile, options)));
    const labels = readIdx(gunzip(await fileBytes(name, labelsFile, options)));
    if (images.shape[0] !== labels.shape[0]) {
        throw new Error(`The dataset "${name}" has ${images.shape[0]} images but ${labels.shape[0]} labels.`);
    }
    return { "images": images.values, "labels": labels.values, "count": labels.shape[0] };
}

/** 60,000 training and 10,000 test images of handwritten digits, 28 x 28. */
export async function loadMnist(options) {
    return {
        "shape": [28, 28],
        "maxValue": 255,
        "classes": DIGIT_CLASSES,
        "train": await idxPart("mnist", "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", options),
        "test": await idxPart("mnist", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", options)
    };
}

/** 60,000 training and 10,000 test images of clothing, 28 x 28. */
export async function loadFashionMnist(options) {
    return {
        "shape": [28, 28],
        "maxValue": 255,
        "classes": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
        "train": await idxPart("fashion-mnist", "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", options),
        "test": await idxPart("fashion-mnist", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", options)
    };
}

/** 3,823 training and 1,797 test images of handwritten digits, 8 x 8, pixels from 0 to 16. */
export async function loadDigits(options) {
    const part = async (fileName) => {
        // Each line: the 64 pixels, then the digit.
        const rows = readRows(textOf(await fileBytes("digits", fileName, options)));
        const images = new Uint8Array(rows.length * 64);
        const labels = new Uint8Array(rows.length);
        rows.forEach((row, index) => {
            if (row.length !== 65) {
                throw new Error(`A row of ${fileName} has ${row.length} values instead of 65.`);
            }
            for (let pixel = 0; pixel < 64; pixel++) {
                images[index * 64 + pixel] = Number(row[pixel]);
            }
            labels[index] = Number(row[64]);
        });
        return { images, labels, "count": rows.length };
    };
    return { "shape": [8, 8], "maxValue": 16, "classes": DIGIT_CLASSES, "train": await part("optdigits.tra"), "test": await part("optdigits.tes") };
}

const CIFAR_PIXELS = 32 * 32;
const CIFAR_IMAGE = 3 * CIFAR_PIXELS;

// The images of CIFAR's binary files. Each record is `labelBytes` bytes of labels (the class;
// for CIFAR-100 the superclass first), then the pixels: 1024 red values, 1024 green, 1024 blue.
function cifarPart(contents, labelBytes) {
    const record = labelBytes + CIFAR_IMAGE;
    const count = contents.reduce((sum, part) => sum + part.length / record, 0);
    if (!Number.isInteger(count)) {
        throw new Error("A CIFAR file does not hold whole images.");
    }
    const images = new Uint8Array(count * CIFAR_IMAGE);
    const labels = new Uint8Array(count);
    const coarseLabels = labelBytes === 2 ? new Uint8Array(count) : null;
    let index = 0;
    for (const part of contents) {
        for (let offset = 0; offset < part.length; offset += record) {
            if (coarseLabels) {
                coarseLabels[index] = part[offset];
            }
            labels[index] = part[offset + labelBytes - 1];
            // The file holds a plane per colour; the images are channels last, so each pixel's
            // red, green and blue go next to each other.
            const pixels = offset + labelBytes;
            const start = index * CIFAR_IMAGE;
            for (let pixel = 0; pixel < CIFAR_PIXELS; pixel++) {
                images[start + pixel * 3] = part[pixels + pixel];
                images[start + pixel * 3 + 1] = part[pixels + CIFAR_PIXELS + pixel];
                images[start + pixel * 3 + 2] = part[pixels + 2 * CIFAR_PIXELS + pixel];
            }
            index++;
        }
    }
    return coarseLabels ? { images, labels, coarseLabels, count } : { images, labels, count };
}

// The files of a CIFAR archive, by their name in the archive.
async function cifarFiles(name, fileName, folder, options) {
    const files = readTar(gunzip(await fileBytes(name, fileName, options)));
    return (file) => {
        const contents = files.get(`${folder}/${file}`);
        if (!contents) {
            throw new Error(`The ${name} archive has no ${file}.`);
        }
        return contents;
    };
}

const lines = (text) => text.split(/\r?\n/).map((line) => line.trim()).filter((line) => line !== "");

/** 50,000 training and 10,000 test photos, 32 x 32 x 3, in 10 classes. */
export async function loadCifar10(options) {
    const file = await cifarFiles("cifar10", "cifar-10-binary.tar.gz", "cifar-10-batches-bin", options);
    return {
        "shape": [32, 32, 3],
        "maxValue": 255,
        "classes": lines(textOf(file("batches.meta.txt"))),
        "train": cifarPart([1, 2, 3, 4, 5].map((batch) => file(`data_batch_${batch}.bin`)), 1),
        "test": cifarPart([file("test_batch.bin")], 1)
    };
}

/**
 * 50,000 training and 10,000 test photos, 32 x 32 x 3, in 100 classes. Each class belongs to
 * one of 20 superclasses: `coarseClasses` names them, and train and test also have
 * `coarseLabels`.
 */
export async function loadCifar100(options) {
    const file = await cifarFiles("cifar100", "cifar-100-binary.tar.gz", "cifar-100-binary", options);
    return {
        "shape": [32, 32, 3],
        "maxValue": 255,
        "classes": lines(textOf(file("fine_label_names.txt"))),
        "coarseClasses": lines(textOf(file("coarse_label_names.txt"))),
        "train": cifarPart([file("train.bin")], 2),
        "test": cifarPart([file("test.bin")], 2)
    };
}

// --- Text -------------------------------------------------------------------------------------

/** 5,574 text messages: { messages }, each { label, text } with the label "spam" or "ham". */
export async function loadSmsSpam(options) {
    const files = readZip(await fileBytes("sms-spam", "smsspamcollection.zip", options));
    const data = files.get("SMSSpamCollection");
    if (!data) {
        throw new Error("The SMS Spam archive has no SMSSpamCollection.");
    }
    return { "messages": readRows(textOf(data), "\t").map(([label, ...text]) => ({ label, "text": text.join("\t") })) };
}

/** Plays by Shakespeare as one string: { text }. */
export async function loadTinyShakespeare(options) {
    return { "text": textOf(await fileBytes("tiny-shakespeare", "input.txt", options)) };
}

// --- By name ----------------------------------------------------------------------------------

export const LOADERS = {
    "iris": loadIris,
    "penguins": loadPenguins,
    "wine": loadWine,
    "breast-cancer": loadBreastCancer,
    "california-housing": loadCaliforniaHousing,
    "digits": loadDigits,
    "mnist": loadMnist,
    "fashion-mnist": loadFashionMnist,
    "cifar10": loadCifar10,
    "cifar100": loadCifar100,
    "sms-spam": loadSmsSpam,
    "tiny-shakespeare": loadTinyShakespeare,
    "beijing-pm25": loadBeijingPm25,
    "cora": loadCora,
    "eng-fra": loadEngFra,
    "adult": loadAdult,
    "movielens-100k": loadMovielens100k,
    "oxford-pets": loadOxfordPets,
    "gpt2-tokenizer": loadGpt2Tokenizer,
    "gpt2": loadGpt2Weights,
    "clip-tokenizer": loadClipTokenizer,
    "bert-tokenizer": loadBertTokenizer,
    "mobilenet-v3-small": loadMobilenetV3SmallWeights,
    "efficientnet-b0": loadEfficientnetB0Weights,
    "convnext-tiny": loadConvnextTinyWeights,
    "deit-tiny": loadDeitTinyWeights,
    "bert-mini": loadBertMiniWeights,
    "smollm-135m": loadSmollmWeights
};

/** Loads a dataset by its name in sources.mjs, such as "mnist". */
export function load(name, options) {
    const loader = LOADERS[name];
    if (!loader) {
        throw new Error(`There is no dataset "${name}". The datasets: ${Object.keys(LOADERS).join(", ")}.`);
    }
    return loader(options);
}
