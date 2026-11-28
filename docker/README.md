# Lumi container image

`ghcr.io/edwinzhancn/lumi:<version>` runs one Lumi node for Linux on amd64
and arm64. The same image serves CPU, NVIDIA CUDA, and Vulkan. A GPU only
needs to be passed into the container; there is no separate image tag for
it. On macOS, install Lumi natively instead, because containers there
cannot reach Metal.

## Run

```yaml
services:
  lumi:
    image: ghcr.io/edwinzhancn/lumi:latest
    restart: unless-stopped
    # Host networking lets Lumilio Photos discover the node with mDNS.
    network_mode: host
    volumes:
      - lumi:/lumi
    environment:
      LUMI_CAPABILITIES: siglip,face,ocr
    # NVIDIA (needs the NVIDIA Container Toolkit):
    # gpus: all
    # Intel or AMD with Vulkan (experimental):
    # devices: [/dev/dri]
    # group_add: [render]
    # environment:
    #   LUMI_RUNTIME: vulkan

volumes:
  lumi:
```

The first start downloads the models into the volume. Follow it with
`docker exec <container> lumi status --watch`; `lumi logs` works too.

Without host networking, publish port 50051 and point Lumilio Photos at
`<host>:50051`, because mDNS does not cross a bridge network.

## Environment

The entrypoint passes these to `lumi apply` on every start. The first four
rows of the table below always apply, with their defaults when unset; the
others apply only when set. Change a setting in the environment: a change
made with `docker exec <container> lumi apply` to something the entrypoint
applies lasts only until the next start.

| Variable | Default | Meaning |
|---|---|---|
| `LUMI_CAPABILITIES` | `siglip,face,ocr` | The capabilities to run, from `siglip`, `face`, `ocr`, and `bioclip`. The others are turned off. |
| `LUMI_RUNTIME` | `auto` | `auto`, `cpu`, `cuda`, or `vulkan`. `auto` is CUDA when the NVIDIA driver is visible, otherwise CPU. Vulkan is experimental, so `auto` never chooses it. |
| `LUMI_DISCOVERY` | `on` | mDNS advertisement: `on` or `off`. |
| `LUMI_INFERENCE_ADDR` | `0.0.0.0:50051` | The Home Native address. |
| `LUMI_SIGLIP_MODEL` | `siglip2-base-patch16-224` | Or `siglip2-so400m-patch14-384`. Changing it changes the embedding space, so Lumilio Photos rebuilds its semantic index. |
| `LUMI_BIOCLIP_DATASET` | `TreeOfLife200MCore` | The BioCLIP label set. |
| `LUMI_REGION` | `cn` when `TZ` is a mainland China zone, otherwise `other` | `cn` downloads from hf-mirror.com, `other` from huggingface.co. |
| `LUMI_NODE_NAME` | the host name | The name the node advertises. |

The control API listens on `127.0.0.1:50052` inside the container (on the
host with host networking) and serves `lumi status`, `lumi logs`, and
`lumi stop`.

## GPUs

- **NVIDIA.** Install the NVIDIA Container Toolkit and add `gpus: all`. The
  toolkit provides `libcuda` from the host driver; the image carries no CUDA
  runtime. The log line `lumi: runtime cuda` confirms the choice.
- **Intel and AMD (Vulkan, experimental).** Add `devices: [/dev/dri]`,
  `group_add: [render]`, and `LUMI_RUNTIME: vulkan`. The entrypoint logs the
  Vulkan devices it finds. A warning that the only device is a CPU means the
  GPU was not passed in and Mesa fell back to llvmpipe. The image has no
  `render` group of its own, so when the name does not resolve, give the
  host's group ID instead, as `getent group render` prints it, for example
  `group_add: ["993"]`.

## Updates

Pull a newer image and recreate the container. `lumi update` refuses to
install inside the container, because binaries replaced there would be lost
when the container is recreated; `lumi update --check` still reports a newer
release.

## Build

The release workflow builds the image from the release tarballs. Put
`lumi-<arch>-unknown-linux-gnu.tar.gz` for each platform in `dist/` at the
repository root (`.dockerignore` sends only those and the entrypoint), then:

```sh
docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile .
docker/smoke.sh <image>   # a single-platform image loaded with --load
```
