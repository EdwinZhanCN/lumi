# v1 platform support

**Tier 1** platforms are primary release targets. Each combination gets a
Lumi runtime build and a BioCLIP 2 inference check before release.
**Tier 2** platforms are also v1 targets. GPU support is scoped to specific
device and driver combinations that pass the same inference check.

The BioCLIP 2 v1 bundle targets **one VMFB per backend**. Lumi and its IREE
runtime are built for each host OS and CPU architecture. The VMFBs can be
reused across the platforms in their row.

| v1 artifact | Tier 1 target platforms | Tier 2 target platforms | Model input |
| --- | --- | --- | --- |
| `cpu.vmfb` | macOS, Linux, and Windows on x86-64 and ARM64 | — | Dynamic batch 1–8 |
| `metal.vmfb` | macOS on Apple Silicon (ARM64) | — | Batch 1 |
| `vulkan.vmfb` | Linux and Windows on x86-64 | Linux and Windows on ARM64 with supported hardware drivers | Batch 1 |
| `cuda.vmfb` | Linux on x86-64 and ARM64 SBSA, including DGX Spark. Windows on x86-64. | Linux on compatible NVIDIA Jetson devices (ARM64). Windows on ARM64 on NVIDIA RTX Spark. | Batch 1 |

- **CPU.** The VMFB contains x86-64 and ARM64 native executables and a
  shared weight archive. It uses IREE's embedded ELF loader. CPU is the
  baseline execution option for every v1 host. [IREE CPU deployment](https://iree.dev/guides/deployment-configurations/cpu/)
- **Vulkan.** Ship SPIR-V compiled for the feature set shared by the
  supported GPUs. Qualification covers device creation and a BioCLIP
  inference with reference output on the target driver. A Vulkan API version
  alone is insufficient to determine support for the model. [IREE Vulkan deployment](https://iree.dev/guides/deployment-configurations/gpu-vulkan/)
- **CUDA.** The planned v1 baseline is `sm_80` PTX for Ampere-class or newer
  NVIDIA GPUs with a driver that can JIT the shipped PTX. Windows ARM64 CUDA
  is scoped to RTX Spark. Jetson platforms need their own qualification.
  [NVIDIA PTX compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#ptx-compatibility) · [NVIDIA CUDA on Windows ARM64](https://docs.nvidia.com/cuda/archive/13.4.2/index.html) · [CUDA for Tegra](https://docs.nvidia.com/cuda/archive/13.4.3/pdf/CUDA-For-Tegra-AppNote.pdf)

## Current development bundle

The [current development manifest](../model-repository/bioclip-2-v1.toml) lists
all four installed VMFBs and their intended host platforms. CPU maps to macOS,
Linux, and Windows on x86-64 and ARM64. Vulkan and CUDA map to Linux and
Windows on those architectures, and Metal maps to Apple Silicon.

- **CPU and Metal.** The current local builds passed the BioCLIP 2 reference
  checks for CPU batches 1–8 and Metal batch one.
- **Vulkan.** The shared SPIR-V 1.3 target uses FP16 compute and storage with
  descriptor bindings and no subgroup operations. GPU qualification is
  pending.
- **CUDA.** The installed VMFB contains `sm_80` PTX 7.6. GPU inference
  qualification is pending.

The Windows runtime builds are pending. The table above records the v1
platform targets.
