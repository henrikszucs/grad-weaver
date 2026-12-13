# Writes model.pt and pytorch.json for main.mjs: a small PyTorch network's state dict, as
# torch.save() writes it, and the scores it gives a few inputs. Run it from this folder with a
# Python that has PyTorch (npm run dependency -- pytorch makes one in .venvs/pytorch/).
import json
import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
torch.save(model.state_dict(), "model.pt")
inputs = torch.linspace(-1, 1, 8).reshape(2, 4)
with torch.no_grad():
    scores = model(inputs)
json.dump({"inputs": inputs.tolist(), "scores": scores.tolist()}, open("pytorch.json", "w"))
