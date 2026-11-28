#!/bin/sh
# Configures Lumi from environment variables with lumi apply, then runs
# lumid in the foreground. docker/README.md describes the variables.
set -eu

home="${LUMI_HOME:-/lumi}"
all="siglip face ocr bioclip"

# A lumid of an earlier container left its process ID here; that number may
# belong to another process now.
rm -f "$home/lumid.pid"

capabilities="$(printf '%s' "${LUMI_CAPABILITIES:-siglip,face,ocr}" | tr ',' ' ')"
enable=""
disable=""
for id in $capabilities; do
    case " $all " in
        *" $id "*) ;;
        *)
            echo "lumi: unknown capability $id in LUMI_CAPABILITIES; use siglip, face, ocr, or bioclip" >&2
            exit 2
            ;;
    esac
done
for id in $all; do
    case " $capabilities " in
        *" $id "*) enable="$enable,$id" ;;
        *) disable="$disable,$id" ;;
    esac
done

set -- --yes --no-start \
    --runtime "${LUMI_RUNTIME:-auto}" \
    --discovery "${LUMI_DISCOVERY:-on}" \
    --inference-addr "${LUMI_INFERENCE_ADDR:-0.0.0.0:50051}"
if [ -n "$enable" ]; then
    set -- "$@" --enable "${enable#,}"
fi
if [ -n "$disable" ]; then
    set -- "$@" --disable "${disable#,}"
fi
if [ -n "${LUMI_SIGLIP_MODEL:-}" ]; then
    set -- "$@" --siglip-model "$LUMI_SIGLIP_MODEL"
fi
if [ -n "${LUMI_BIOCLIP_DATASET:-}" ]; then
    set -- "$@" --bioclip-dataset "$LUMI_BIOCLIP_DATASET"
fi
if [ -n "${LUMI_REGION:-}" ]; then
    set -- "$@" --region "$LUMI_REGION"
fi
if [ -n "${LUMI_NODE_NAME:-}" ]; then
    set -- "$@" --node-name "$LUMI_NODE_NAME"
fi

lumi --lang en apply "$@"

runtime="$(sed -n 's/^backend = "\(.*\)"$/\1/p' "$home/lumid.toml" | sort -u | tr '\n' ' ')"
echo "lumi: runtime ${runtime:-none}"
case " $runtime " in
    *" vulkan "*)
        # Mesa falls back to llvmpipe, a CPU device, when no GPU is passed in.
        devices="$(vulkaninfo --summary 2>/dev/null | sed -n 's/^[[:space:]]*\(deviceName\|deviceType\)[[:space:]]*=[[:space:]]*/\1 /p')"
        if [ -z "$devices" ]; then
            echo "lumi: warning: no Vulkan device; pass the GPU with devices: [/dev/dri]" >&2
        else
            printf '%s\n' "$devices" | sed 's/^/lumi: vulkan /'
            if ! printf '%s\n' "$devices" | grep -q -E 'INTEGRATED_GPU|DISCRETE_GPU'; then
                echo "lumi: warning: the only Vulkan device is a CPU; pass the GPU with devices: [/dev/dri]" >&2
            fi
        fi
        ;;
esac

# lumid takes this shell's process ID, which lumi status reports as its own.
echo "$$" > "$home/lumid.pid"
exec lumid --config "$home/lumid.toml"
