"""HorizonNet (ZInD) → ONNX. Uruchamiać: python -I export_hnet.py <hnet_dir> <ckpt> <out.onnx>"""
import sys

import numpy as np
import torch
import torchvision.models as tvm

hnet_dir, ckpt, out = sys.argv[1:4]
sys.path.insert(0, hnet_dir)
# bez pobierania wag ImageNet (i tak nadpisujemy wagami ZInD)
for name in ("resnet18", "resnet34", "resnet50"):
    orig = getattr(tvm, name)
    setattr(tvm, name, lambda pretrained=False, _o=orig, **kw: _o(weights=None))
import model as hm  # noqa: E402

d = torch.load(ckpt, map_location="cpu", weights_only=True)
net = hm.HorizonNet(**d["kwargs"])
missing, unexpected = net.load_state_dict(d["state_dict"], strict=False)
print("brakujące:", missing, "nadmiarowe:", unexpected)
net.eval()
x = torch.rand(1, 3, 512, 1024)
with torch.no_grad():
    bon, cor = net(x)
torch.onnx.export(net, x, out, input_names=["image"], output_names=["bon", "cor"], opset_version=17, dynamo=False)
import onnxruntime as ort  # noqa: E402

s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
b2, c2 = s.run(None, {"image": x.numpy()})
print("kształty:", tuple(bon.shape), tuple(cor.shape), "| max różnica ONNX vs torch:", float(np.abs(b2 - bon.numpy()).max()), float(np.abs(c2 - cor.numpy()).max()))
