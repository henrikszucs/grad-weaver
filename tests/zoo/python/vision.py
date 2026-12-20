"""torchvision's models for the zoo (zoo.py): each function takes the spec's options and gives the
module as torchvision builds it, with its own initialization (zoo.py seeds it first)."""

import torchvision


def resnet18(options):
    return torchvision.models.resnet18(num_classes=options["classes"])
