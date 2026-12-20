"""Samples of Oxford-IIIT Pets for the zoo's U-Net (tests/zoo/unet.test.js), which GradWeaver cannot
decode (JPEG, PNG): each image and its trimap, read from the published archives, resized to
`size` x `size` (the image bilinear, the trimap by its nearest pixel), the image's colours as
floats normalized by ImageNet's means and deviations, channels last, the trimap's classes from 0
(pet 0, background 1, border 2). Written as raw little-endian arrays, as the zoo hands its batches
over, with arrays.json of their dtypes and shapes:

    python tests/zoo/python/pets.py <images.tar.gz> <annotations.tar.gz> <folder> <size> <spec.json>

spec.json: { parts: { name: { list: "trainval" | "test", from, to } } } gives <name>-x.bin
(images, float32) and <name>-y.bin (classes, int32): the images of the list's lines from to to.
"""

import io
import json
import os
import sys
import tarfile

import numpy
from PIL import Image

MEAN = numpy.array([0.485, 0.456, 0.406], dtype=numpy.float32)
DEVIATION = numpy.array([0.229, 0.224, 0.225], dtype=numpy.float32)


def names_of(annotations, list_name):
    """The image names of a list (trainval.txt, test.txt): the first word of each line."""
    text = annotations.extractfile(f"annotations/{list_name}.txt").read().decode("utf-8")
    return [line.split()[0] for line in text.splitlines() if line.strip()]


def main(images_path, annotations_path, folder, size, spec_path):
    with open(spec_path, encoding="utf-8") as file:
        parts = json.load(file)["parts"]
    with tarfile.open(annotations_path, "r:gz") as annotations:
        lists = {name: names_of(annotations, name) for name in ("trainval", "test")}
        chosen = {part: lists[info["list"]][info["from"]:info["to"]] for part, info in parts.items()}
        wanted = {name for names in chosen.values() for name in names}
        trimaps = {}
        for member in annotations:
            name = os.path.splitext(os.path.basename(member.name))[0]
            if member.name.startswith("annotations/trimaps/") and member.name.endswith(".png") and name in wanted and not name.startswith("."):
                trimaps[name] = Image.open(io.BytesIO(annotations.extractfile(member).read())).resize((size, size), Image.NEAREST)
    images = {}
    with tarfile.open(images_path, "r:gz") as archive:
        for member in archive:
            name = os.path.splitext(os.path.basename(member.name))[0]
            if member.name.endswith(".jpg") and name in wanted:
                images[name] = Image.open(io.BytesIO(archive.extractfile(member).read())).convert("RGB").resize((size, size), Image.BILINEAR)
    shapes = {}
    for part, names in chosen.items():
        x = numpy.stack([(numpy.asarray(images[name], dtype=numpy.float32) / 255 - MEAN) / DEVIATION for name in names]).astype(numpy.float32)
        y = numpy.stack([numpy.asarray(trimaps[name], dtype=numpy.int32) - 1 for name in names]).astype(numpy.int32)
        x.tofile(os.path.join(folder, f"{part}-x.bin"))
        y.tofile(os.path.join(folder, f"{part}-y.bin"))
        shapes[f"{part}-x"] = {"dtype": "float32", "shape": list(x.shape)}
        shapes[f"{part}-y"] = {"dtype": "int32", "shape": list(y.shape)}
    with open(os.path.join(folder, "arrays.json"), "w", encoding="utf-8") as file:
        json.dump(shapes, file)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
