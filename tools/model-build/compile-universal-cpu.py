"""Compile one VMFB with AArch64 and x86-64 CPU executables."""

import argparse
import re
import subprocess

PROBE = """
func.func @probe(%arg: tensor<4xf32>) -> tensor<4xf32> {
  %0 = arith.addf %arg, %arg : tensor<4xf32>
  return %0 : tensor<4xf32>
}
"""


def executable_target(compiler, arch, executable_format):
    # Let the compiler produce the attributes for each triple, including its
    # data layout and encoding resolver. The flags alone describe one target.
    result = subprocess.run(
        [
            compiler,
            "-",
            "--compile-to=preprocessing",
            "--iree-hal-target-device=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
            f"--iree-llvmcpu-target-triple={arch}-unknown-unknown-eabi-elf",
            "--iree-llvmcpu-target-cpu=generic",
        ],
        input=PROBE,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    prefix = f'#hal.executable.target<"llvm-cpu", "{executable_format}",'
    match = re.search(rf'#hal.device.target<"local", \[({prefix}[^\n]*)\]>', result.stdout)
    if match is None:
        raise RuntimeError(f"could not read the {arch} CPU target from iree-compile")
    return match.group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Model MLIR bytecode")
    parser.add_argument("output", help="Output VMFB file")
    parser.add_argument("--iree-compile", default="iree-compile")
    parser.add_argument("flags", nargs="*", help="Further iree-compile flags, after --")
    args = parser.parse_args()
    targets = [
        executable_target(args.iree_compile, "aarch64", "embedded-elf-arm_64"),
        executable_target(args.iree_compile, "x86_64", "embedded-elf-x86_64"),
    ]
    device = '#hal.device.target<"local", [' + ", ".join(targets) + "]>"
    subprocess.run(
        [
            args.iree_compile,
            args.source,
            f"--iree-hal-target-device={device}",
            "--iree-opt-level=O2",
            *args.flags,
            "-o",
            args.output,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
