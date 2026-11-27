"""Export SigLIP 2 text and vision towers to IREE MLIR bytecode."""

import argparse
import json
from pathlib import Path

import iree.turbine.aot as aot
import numpy as np
from PIL import Image
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F
from transformers import SiglipModel


SEQ_LEN = 64


def load_aesthetic_head(path, embedding_dim):
    widths = [embedding_dim, 1024, 128, 64, 16, 1]
    layers = []
    for input_width, output_width in zip(widths, widths[1:]):
        layers.append(nn.Linear(input_width, output_width))
        if output_width != 1:
            layers.append(nn.ReLU())
    head = nn.Sequential(*layers)
    head.load_state_dict(load_file(path))
    return head.eval()


class Text(nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.tower = tower

    def forward(self, input_ids):
        return self.tower(input_ids=input_ids).pooler_output


class Vision(nn.Module):
    def __init__(self, tower, aesthetic):
        super().__init__()
        self.tower = tower
        self.aesthetic = aesthetic

    def forward(self, pixels):
        pooled = self.tower(pixel_values=pixels).pooler_output
        score = self.aesthetic(F.normalize(pooled.float(), dim=-1, eps=1e-6))
        return pooled, score.squeeze(-1)


class LayerNormF32(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(),
                            self.bias.float(), self.eps).to(x.dtype)


def protect_layer_norms(module):
    for name, child in module.named_children():
        if type(child) is nn.LayerNorm:
            replacement = LayerNormF32(child.normalized_shape, eps=child.eps)
            replacement.load_state_dict(child.state_dict())
            setattr(module, name, replacement)
        else:
            protect_layer_norms(child)


def write_reference(args, text, vision, image_size):
    tokenizer = Tokenizer.from_file(str(args.upstream / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=SEQ_LEN)
    texts = ["a yellow bird on a branch", "海边的日落", "", "a red fox " * 32]
    fixtures = {"text": [], "vision": []}
    pixel_fixtures = []
    with torch.no_grad():
        for value in texts:
            ids = tokenizer.encode(value).ids
            embedding = text(torch.tensor([ids], dtype=torch.int32))
            fixtures["text"].append({"input": value, "ids": ids,
                                     "embedding": F.normalize(embedding)[0].tolist()})
        for path in args.images:
            with Image.open(path) as image:
                resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                pixels = np.array(resized, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
            embedding, score = vision(torch.from_numpy(pixels).unsqueeze(0))
            fixtures["vision"].append({"input": path.name, "embedding": F.normalize(embedding)[0].tolist(),
                                       "aesthetic_score": score[0].item()})
            pixel_fixtures.append(pixels.astype("<f4").tobytes())
    (args.output / "reference.json").write_text(json.dumps(fixtures, ensure_ascii=False))
    (args.output / "reference-pixels.f32").write_bytes(b"".join(pixel_fixtures))


def export(text, vision, path, max_batch, image_size):
    modules = nn.Module()
    modules.text = text
    modules.vision = vision
    programs = aot.FxProgramsBuilder(modules)
    size = 1 if max_batch == 1 else 2
    batch = None if max_batch == 1 else torch.export.Dim("batch", min=1, max=max_batch)
    with torch.no_grad():
        @programs.export_program(
            args=(torch.zeros((size, SEQ_LEN), dtype=torch.int32),),
            dynamic_shapes=None if batch is None else {"ids": {0: batch}},
        )
        def encode_text(model, ids):
            return model.text(ids)

        @programs.export_program(
            args=(torch.zeros((size, 3, image_size, image_size), dtype=torch.float16),),
            dynamic_shapes=None if batch is None else {"pixels": {0: batch}},
        )
        def encode_image(model, pixels):
            return model.vision(pixels)

        result = aot.export(programs, module_name="module")
    with path.open("wb") as file:
        result.mlir_module.operation.write_bytecode(file)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--aesthetic-weights", type=Path, required=True)
    parser.add_argument("--images", nargs="*", type=Path, default=[])
    parser.add_argument("--cpu-max-batch", type=int, default=1)
    args = parser.parse_args()
    if args.cpu_max_batch < 1:
        parser.error("--cpu-max-batch must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    model = SiglipModel.from_pretrained(args.upstream, dtype=torch.float32,
                                       attn_implementation="eager", local_files_only=True)
    image_size = model.config.vision_config.image_size
    embedding_dim = model.config.vision_config.hidden_size
    text = Text(model.text_model).eval()
    aesthetic = load_aesthetic_head(args.aesthetic_weights, embedding_dim)
    vision = Vision(model.vision_model, aesthetic).eval()
    write_reference(args, text, vision, image_size)
    for tower in (text.tower, vision.tower):
        protect_layer_norms(tower)
        tower.half()
    export(text, vision, args.output / "siglip2.b1.mlirbc", 1, image_size)
    if args.cpu_max_batch > 1:
        export(text, vision, args.output / f"siglip2.b1to{args.cpu_max_batch}.mlirbc",
               args.cpu_max_batch, image_size)


if __name__ == "__main__":
    main()
