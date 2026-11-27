"""Compile a batch-one Metal VMFB with MLX GEMM dispatches."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def siglip_shapes(width, feed_forward, image_tokens, heads):
    head_dim = width // heads
    linears = [
        (tokens, n, k)
        for tokens in (64, image_tokens)
        for n, k in ((width, width), (feed_forward, width), (width, feed_forward))
    ]
    attention = [
        shape
        for tokens in (64, image_tokens)
        for shape in ((heads, tokens, tokens, head_dim), (heads, tokens, head_dim, tokens))
    ]
    return linears, attention


SHAPES = {
    "bioclip-2": (
        [(257, 1024, 1024), (257, 4096, 1024), (257, 1024, 4096)],
        [(16, 257, 257, 64), (16, 257, 64, 257)],
    ),
    "siglip2-base-patch16-224": siglip_shapes(768, 3072, 196, 12),
    "siglip2-so400m-patch14-384": siglip_shapes(1152, 4304, 729, 16),
}


def dimensions(shape):
    return "x".join(map(str, shape))


def compile_vmfb(args, work):
    linears, attention = SHAPES[args.model_id]
    source = work / "input.mlir"
    spec = work / "mlx-gemm.mlir"
    dumps = work / "dispatches"
    candidate = work / "metal.vmfb"
    # Textual MLIR bridges the bytecode versions of the Torch and Metal compilers.
    subprocess.run(
        [args.input_compiler, args.source, "--iree-hal-target-device=metal",
         "--compile-to=preprocessing", "-o", source], check=True
    )
    rules = [arg for flag, shapes in (("--linear", linears), ("--gemm", attention))
             for shape in dict.fromkeys(shapes) for arg in (flag, dimensions(shape))]
    subprocess.run(
        [sys.executable, args.rules, args.metallib.resolve(), spec,
         "--arch", args.arch, "--nax", "off", *rules], check=True
    )
    subprocess.run(
        [args.metal_compiler, source, "--compile-from=input", "--iree-hal-target-device=metal",
         f"--iree-preprocessing-transform-spec-filename={spec}",
         f"--iree-hal-dump-executable-benchmarks-to={dumps}", "-o", candidate], check=True
    )

    # Workload dimensions are part of the benchmark symbol for each extern GEMM.
    matched = set()
    for dispatch in dumps.glob("*_extern_dispatch*_benchmark.mlir"):
        matched.update(re.findall(r"mlx_gemm_\w+?_(\d+x\d+x\d+x\d+)_buffer", dispatch.read_text()))
    expected = {dimensions((1, *shape)) for shape in linears}
    expected.update(map(dimensions, attention))
    missing = sorted(expected - matched)
    if missing:
        raise SystemExit("Missing external GEMM workloads: " + ", ".join(missing))
    print(f"Verified {len(expected)} external GEMM workloads")
    candidate.replace(args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_id", choices=SHAPES)
    p.add_argument("source", type=Path, help="batch-one Torch MLIR bytecode")
    p.add_argument("output", type=Path)
    p.add_argument("--input-compiler", type=Path, required=True, help="IREE compiler with Torch input")
    p.add_argument("--metal-compiler", type=Path, required=True, help="IREE compiler with external Metal executables")
    p.add_argument("--rules", type=Path, required=True, help="iree-inference's mlx_kernels.py")
    p.add_argument("--metallib", type=Path, required=True)
    p.add_argument("--arch", required=True, help="Metal architecture used for tile selection")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        compile_vmfb(args, Path(directory))


if __name__ == "__main__":
    main()
