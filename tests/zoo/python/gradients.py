"""The gradient of a model's scores with respect to its images, which GradWeaver's ops.predict()
in a Computation gives (docs/plans/done/2026-12-30-models-in-computations.md, step 3): in inference
mode, of the sum of each image's score of class `sample % classes`, channels last as the zoo's
images are given."""

import torch


def input_gradient(model, images, autocast):
    """The gradient for `images` (channels first, as the model takes them) of a model in inference
    mode, under `autocast` (a context), in the images' dtype."""
    images = images.detach().requires_grad_()
    with autocast:
        scores = model(images)
    # A 16-bit model's scores in float32, as a loss takes them.
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    picks = torch.arange(scores.shape[0], device=scores.device) % scores.shape[1]
    (gradient,) = torch.autograd.grad(scores.gather(1, picks[:, None]).sum(), images)
    return gradient.permute(0, 2, 3, 1)
