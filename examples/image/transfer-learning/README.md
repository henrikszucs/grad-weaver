# Transfer learning

A network trained on some classes, reused for others. From many photos, a network learns features that are worth more than its own task: edges, textures, shapes. A new task with few photos of its own can start from them, rather than from weights drawn at random. Here, on CIFAR-10's colour photos:

- **A network trained elsewhere:** a small convolutional network learns five of the classes (airplane, automobile, bird, cat, deer) from 25,000 photos, and is exported to a file and imported back, as a network downloaded from elsewhere would be.
- **Its convolutions, frozen, under a new last layer:** a new model holds the imported network as one layer, `gw.layers.Nested`, cut after its layer `"flatten"` (`outputs`, by the names its `summary()` lists), which keeps its convolutions and leaves out the two Dense layers that told the old classes apart, and with its weights frozen (`trainable: false`). A new Dense layer scores the other five classes (dog, frog, horse, ship, truck), and only it learns, from 50 photos of each.
- **The whole of it fine-tuned:** that model is nested in turn, and every weight it holds trains (`trainable: true`, the default), the convolutions that the first model froze too, at a tenth of the rate, so that they move only a little toward the new classes.
- **From scratch:** the same network, its weights drawn anew, learns the new classes from the same 250 photos.

On "cuda" (an RTX 3090) the first network gets 80.7% of its own classes' test photos right. Of the 5,000 test photos of the new classes, the frozen network under its new last layer gets 72.8% right, fine-tuned 73.5%, and the same network from scratch 60.6%: twelve points more from the same 250 photos, because the convolutions learned from the old classes what tells photos apart, and the new last layer only has to learn to read them. Fine-tuning adds little here: 250 photos leave the convolutions little more to learn.

Where to cut matters. Cut after `"features"` instead, the Dense layer of 128 numbers before the old scores, and the frozen network gets 58.4% right, less than from scratch, even with its new last layer trained for 30 epochs rather than 5 (cut after `"flatten"` and trained as long, 75.1%): those 128 numbers were trained to tell airplanes, cars, birds, cats and deer apart, and keep little else of a photo.

Run it: `node examples/image/transfer-learning/main.mjs`. On a GPU it takes about 20 seconds, most of them the first network's training. On the CPU, which is much slower, the first network learns from 6,000 photos for 2 epochs, the models after it train for fewer epochs, and each is measured on 1,000 test photos: on one thread of `"wasm"` it takes about four and a half minutes, and the first network gets 64.0% of its classes right; then 65.6% frozen, 68.5% fine-tuned and 63.3% from scratch. A network that learned less has less to give.

- [main.mjs](main.mjs): the tutorial: the first network trained and its file imported, the two nested models, the network from scratch, and the accuracy of each on the test photos of the new classes

The dataset comes from the repository's [datasets/](../../../datasets/) folder, which `npm run dependency` fills; `loadCifar10()` downloads it (162 MB) if it is missing. Its source and license are in [datasets/README.md](../../../datasets/README.md).
