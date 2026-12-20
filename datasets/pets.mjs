// Oxford-IIIT Pets (Parkhi et al., 2012): its images are JPEGs and its trimaps PNGs, which nothing
// here decodes (the zoo's PyTorch side does: tests/zoo/python/pets.py). The loader reads the lists
// of its two parts from the annotations' archive, and checks both archives' hashes.

import { fileBytes } from "./files.mjs";
import { gunzip, readTar, textOf } from "./readers.mjs";

/**
 * Oxford-IIIT Pets' lists: { trainval, test }, each image's { name, classId (its breed, 1 to 37),
 * species (1 cat, 2 dog), breedId (within its species) }, in the published order. The images
 * (images.tar.gz: images/<name>.jpg) and the trimaps (annotations.tar.gz:
 * annotations/trimaps/<name>.png, 1 pet, 2 background, 3 border) stay in their archives.
 */
export async function loadOxfordPets(options) {
    await fileBytes("oxford-pets", "images.tar.gz", options);
    const files = readTar(gunzip(await fileBytes("oxford-pets", "annotations.tar.gz", options)));
    const list = (part) => {
        const file = files.get(`annotations/${part}.txt`);
        if (!file) {
            throw new Error(`The Oxford-IIIT Pets annotations have no ${part}.txt.`);
        }
        return textOf(file).split("\n").filter((line) => line.trim() !== "" && !line.startsWith("#")).map((line) => {
            const [name, classId, species, breedId] = line.trim().split(/\s+/);
            return { name, "classId": Number(classId), "species": Number(species), "breedId": Number(breedId) };
        });
    };
    return { "trainval": list("trainval"), "test": list("test") };
}
