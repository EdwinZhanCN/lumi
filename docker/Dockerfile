# The Lumi container image: lumi and lumid from the release tarballs of the
# same version, for linux/amd64 and linux/arm64. One image serves CPU, CUDA,
# and Vulkan; the entrypoint chooses the runtime (docker/README.md).
#
# Build context: a directory whose dist/ holds
# lumi-<arch>-unknown-linux-gnu.tar.gz for each target platform, as the
# release workflow lays it out.
FROM debian:bookworm-slim

# ca-certificates: model downloads. tini: PID 1, forwards signals to lumid.
# libvulkan1, mesa-vulkan-drivers: Vulkan on Intel and AMD GPUs; vulkaninfo
# names the device. CUDA's libcuda comes from the NVIDIA container toolkit.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates tini libvulkan1 mesa-vulkan-drivers vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

ARG TARGETARCH
RUN --mount=type=bind,source=dist,target=/dist \
    case "$TARGETARCH" in \
        amd64) target=x86_64-unknown-linux-gnu ;; \
        arm64) target=aarch64-unknown-linux-gnu ;; \
        *) echo "unsupported architecture $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && tar -xzf "/dist/lumi-$target.tar.gz" -C /tmp \
    && install -m 0755 "/tmp/lumi-$target/lumi" "/tmp/lumi-$target/lumid" /usr/local/bin/ \
    && rm -r "/tmp/lumi-$target" \
    && lumi --version && lumid --version

COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/lumi-entrypoint

# LUMI_HOME holds the settings, the lumid configuration, and the models.
ENV LUMI_HOME=/lumi \
    LUMI_CONTAINER=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
VOLUME /lumi
EXPOSE 50051

LABEL org.opencontainers.image.source="https://github.com/EdwinZhanCN/lumi" \
      org.opencontainers.image.description="Lumi, the Home Native inference node of Lumilio Photos" \
      org.opencontainers.image.licenses="MIT"

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/lumi-entrypoint"]
