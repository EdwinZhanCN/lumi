#!/bin/sh
set -eu
if [ "$#" -ne 1 ]; then
    printf '%s\n' 'usage: generate-go-proto.sh <sdk-checkout>' >&2
    exit 2
fi
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
sdk=$(CDPATH='' cd -- "$1" && pwd)
# The SDK owns proto/home_native/v2/home_native.proto, and Lumi keeps a
# verbatim copy for its server. Only the Lumi control plane is generated
# from this checkout.
if ! cmp -s "$root/proto/home_native/v2/home_native.proto" "$sdk/proto/home_native/v2/home_native.proto"; then
    printf '%s\n' 'proto/home_native/v2/home_native.proto differs from the SDK copy' >&2
    exit 1
fi
"${PROTOC:-protoc}" -I "$root/proto" \
    --go_out=paths=source_relative:"$sdk/proto" \
    --go-grpc_out=paths=source_relative:"$sdk/proto" \
    "$root/proto/lumi/control/v2/control.proto"
