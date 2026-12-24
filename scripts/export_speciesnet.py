#!/usr/bin/env python3
"""Make the model directory for pyzm's SpeciesNet backend.

Downloads MegaDetector v1000 "sorrel" and Google's SpeciesNet classifier, and
writes them as ONNX files that OpenCV can run:

    <out>/megadetector.onnx   finds animals (AGPL-3.0 tools, YOLO11s, 960x960)
    <out>/speciesnet.onnx     names them (Apache-2.0, 480x480, 2498 classes)

Run it anywhere but in the system's Python: it needs PyTorch and brings its own
OpenCV.

    python3 -m venv ~/snexport && . ~/snexport/bin/activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install speciesnet ultralytics onnx onnxslim
    python scripts/export_speciesnet.py speciesnet/

Then copy the directory to /var/lib/zmeventnotification/models/ on the detector.
"""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

MD_URL = "https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-sorrel.pt"
MD_SHA256 = "842b5a61b3aeda8fec81b384ef1e9bcc6f042dbac73e2826e3fbf815f9ac0389"
SPECIESNET = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
SPECIESNET_SHA256 = "d099632044e92a0446869e06e5eb282e24706d5266b4acf5b42f5f23e2b50ade"


def check(file: Path, expected: str) -> None:
    """Stop unless *file* is the known one: a .pt file can run code when it is loaded."""
    found = hashlib.sha256(file.read_bytes()).hexdigest()
    if found != expected:
        raise SystemExit(f"{file.name}: SHA-256 is {found}, expected {expected}")


def export_detector(out: Path, size: int) -> None:
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        pt = Path(tmp) / "megadetector.pt"
        with urllib.request.urlopen(MD_URL, timeout=20) as response, pt.open("wb") as f:
            shutil.copyfileobj(response, f)
        check(pt, MD_SHA256)
        onnx_file = YOLO(pt).export(format="onnx", imgsz=size, opset=20)
        shutil.move(onnx_file, out / "megadetector.onnx")


def export_classifier(out: Path) -> None:
    import onnx
    import onnxslim
    import torch
    from speciesnet.utils import ModelInfo

    info = ModelInfo(SPECIESNET)
    check(Path(info.classifier), SPECIESNET_SHA256)
    net = torch.load(info.classifier, map_location="cpu", weights_only=False).eval()
    names = [n.strip() for n in Path(info.classifier_labels).read_text(encoding="utf-8").splitlines()]

    class Wrapper(torch.nn.Module):
        """Takes pictures the way OpenCV lays them out, returns scores from 0 to 1."""

        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.softmax(self.net(x.permute(0, 2, 3, 1)), -1)

    file = out / "speciesnet.onnx"
    torch.onnx.export(
        Wrapper(), (torch.rand(1, 3, 480, 480),), str(file), opset_version=17,
        input_names=["images"], output_names=["scores"], dynamo=False,
    )
    model = onnxslim.slim(onnx.load(file))
    classes = model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value
    if classes != len(names):
        raise SystemExit(f"the classifier has {classes} classes but {len(names)} labels")
    onnx.helper.set_model_props(
        model, {"task": "classify", "imgsz": "[480, 480]", "names": repr(dict(enumerate(names)))}
    )
    onnx.save(model, file)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="directory to write, e.g. speciesnet/")
    ap.add_argument("--size", type=int, default=960, help="input size of the detector (default 960, 640 is faster)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    export_detector(args.out, args.size)
    export_classifier(args.out)
    for f in sorted(args.out.glob("*.onnx")):
        print(f"{f}  {f.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
