# Classification

The network picks one answer out of a fixed set of classes. It gives one score per class, and the answer is the class with the highest score. With two classes, one score is enough: above 0 means one class, below 0 the other.

| Task | Data | What it shows |
|---|---|---|
| [iris/](iris/) | 150 flowers, 4 measurements, 3 species | the classic first dataset: reading a CSV file, a fair test set, scaling, a confusion matrix |
| [penguins/](penguins/) | 344 penguins, measurements and categories, 3 species | preparing real data: incomplete rows, one-hot encoding, measurements in different units |
| [rare-faults/](rare-faults/) | sensor readings, 1 in 50 a fault, 2 or 3 classes | a rare class: precision, recall, F1 and AUC instead of accuracy, class weights, early stopping |
| [spirals/](spirals/) | points in a square, 3 classes | softmax cross-entropy and accuracy explained, a map of what the network learned |
| [image/mnist/](../image/mnist/) | handwritten digits, 10 classes | a convolutional network, a real dataset, training on the GPU, looking at the mistakes |
| [image/cifar10/](../image/cifar10/) | colour photos, 10 classes | a convolutional network for photos, batch normalization and dropout, overfitting; a residual network (`resnet.mjs`) |
| [image/transfer-learning/](../image/transfer-learning/) | colour photos, 5 classes, 50 photos of each | a network trained on other classes reused: frozen under a new last layer, then fine-tuned (`gw.layers.Nested`), beside the same network from scratch |
| [image/shapes/](../image/shapes/) | drawn shapes, 4 classes | images as input, without a download |
| [video/motion/](../video/motion/) | clips of 4 frames, 5 classes | why one frame is not enough; 3-D convolutions and global pooling |
| [nlp/sentiment/](../nlp/sentiment/) | short reviews, 2 classes | one score for two classes, binary cross-entropy |

Run one with `node examples/<category>/<task>/main.mjs`, for example `node examples/classification/iris/main.mjs`.

The tutorials use GradWeaver's losses and metrics for classes: `gw.losses.SoftmaxCrossEntropy` with `gw.metrics.CategoricalAccuracy` for one class out of several, and `gw.losses.BinaryCrossEntropy` with `gw.metrics.BinaryAccuracy` for yes or no ([nlp/sentiment/](../nlp/sentiment/main.mjs)). Both losses take scores and turn them into probabilities themselves, so the last layer has no activation; [spirals/](spirals/main.mjs) explains what they compute. Where one class is rare, accuracy says little: [rare-faults/](rare-faults/main.mjs) measures with `Precision`, `Recall`, `F1` and `AUC`, and weights the rare class in the loss (`positiveWeight`, `classWeights`).
