# Lumi RPC v2

Lumi serves inference on a configurable address and opens a separate loopback
listener for process status and logs. The RPC version is independent of the
model bundle revision.

From the repository root, save this configuration as `lumid.toml`.

```toml
inference_addr = "127.0.0.1:50051"
control_addr = "127.0.0.1:50052"

[download]
endpoint = "https://huggingface.co"

[[models]]
id = "siglip2-base-patch16-224"
revision = "v1"
space_id = "siglip2-base-patch16-224/v1"
manifest = "models/siglip2-base-patch16-224/v1/manifest.toml"
backend = "cpu"
```

```sh
cargo run --release -p lumid -- --config lumid.toml
```

The manifest path is relative to the TOML file unless it is absolute. To
offer [SigLIP 2 SO400M](siglip2-so400m.md), add a model entry using
`siglip2-so400m-patch14-384` and its own manifest and embedding space. Select
`cpu`, `metal`, `vulkan`, or `cuda` according to the installed runtime and
model artifact. SigLIP 2 on CPU gathers requests for up to 2 ms, within the
model's batch limit. GPU artifacts execute single requests.

## Model installation

With a `[download]` section, Lumi installs the bundle files that a model
needs and reports `MODEL_PHASE_DOWNLOADING` with the bytes on disk out of
the bundle total. Use `https://hf-mirror.com` as the endpoint in mainland
China. Without the section, every bundle must already be installed, and a
model with missing files fails.

- **Manifest.** When the configured manifest is missing, Lumi writes its
  built-in copy from [`model-repository/`](../model-repository/). An
  existing manifest is used as it is.
- **Files.** Lumi fetches only the files for the configured backend, the
  host platform, and the selected BioCLIP dataset. They come from
  `<endpoint>/edvv1n/<model-id>/resolve/<revision>/<revision>/<path>`.
- **Integrity.** A file downloads to `<name>.part` beside its destination.
  After an interruption, the next attempt or start resumes it with an HTTP
  range. Lumi checks the SHA-256 and size from the manifest before it renames
  the file into place, and again when it loads the model.
- **Concurrency.** Models install and load independently, so a node offers
  its ready models while others download. A lock file in the bundle
  directory keeps a second process from installing the same bundle.

Lumi retries a failed request three times. A file that still fails, or a
full disk, fails only that model, with the reason in its status.

For LAN discovery, bind inference to a LAN address or `0.0.0.0` and add a
unique top-level `node_name`. Lumi advertises the Home Native DNS-SD service
type `_homenative._tcp.local.` with that instance name. You can also configure
the Go SDK with static inference endpoints. Control stays on loopback for
either setup.

## Inference

Lumi is a [Home Native v2](https://github.com/EdwinZhanCN/Lumen-SDK/blob/main/docs/home-native/protocol.md)
node. The Lumen SDK owns the protocol and its
[contract registry](https://github.com/EdwinZhanCN/Lumen-SDK/blob/main/docs/home-native/contracts.md).
[`home_native.proto`](../proto/home_native/v2/home_native.proto) and the
contract files in [`contracts/`](../contracts/) are verbatim copies of the SDK
files, listed with their SHA-256 values in
[`home-native.lock`](../home-native.lock). Each ready model publishes one
offering per contract it serves.

| Model | Contracts | Attributes |
|---|---|---|
| SigLIP 2 Base, SO400M | `hn.embed.text/1`, `hn.embed.image/1` | `embedding.space`, `embedding.dim`; images add `image.scores=aesthetic` |
| [YuNet + SFace](face-recognition.md) | `hn.face.recognize/1` | `embedding.space`, `embedding.dim` |
| [BioCLIP 2](bioclip-2.md) | `hn.classify.image/1` | `classify.domain=species`, `classify.label_set` |
| [PP-OCRv6 tiny](ocr.md) | `hn.ocr/1` | `ocr.languages` |

Every offering also carries the common attribute `exec.device`: `cpu` for
the CPU backend, `gpu` for Metal, CUDA, and Vulkan. Clients send work to GPU
offerings first.

`default_model` marks the default SigLIP 2 offerings. It is required only
when the node serves both SigLIP 2 models; otherwise the configured SigLIP 2
model is the default. The face, BioCLIP, and OCR models are always the
defaults for their contracts. A model is
offered only after warmup and stops being offered when it fails or the node
stops. Models that produce embeddings need a `space_id`; BioCLIP has none and
takes an optional `dataset`.

`Describe` returns the node descriptor. With `watch`, it streams a complete
descriptor after each change. A new `instance_id` starts a new generation
sequence. Standard gRPC health reports `SERVING` for
`home_native.v2.HomeNative` while the node lists at least one offering.

`Invoke` performs one operation. The first message carries the header: the
contract, an optional model ID and revision, the content type, and JSON
`params`. The body may span several messages. The response header names the
model that served the request, and the one response item is the contract's
JSON document. Compare vectors only within the same `embedding.space`, which
identifies the weights and preprocessing. A change to either requires a new
space and index. The Photos semantic search adapter selects offerings in its
default index's space. Indexes built under an earlier space need a matching
space configuration or reindexing.

The image contracts accept JPEG, PNG, and WebP up to 16 MiB. Text is UTF-8 up
to 64 KiB. `hn.classify.image/1` takes `top_k` from 1 to 100; any other
parameter is `INVALID_ARGUMENT`. Lumi reports the protocol's gRPC statuses: `NOT_FOUND` for
a contract or model it does not serve, `UNAVAILABLE` while a model loads or
the node stops, and `RESOURCE_EXHAUSTED` when a model queue is full.

## Local control

[`lumi.control.v2.Control`](../proto/lumi/control/v2/control.proto) offers
`GetStatus`, `WatchStatus`, `TailLogs`, and `Shutdown`. The instance ID stays
stable across subscriptions and changes on restart. Snapshots carry the
operating system process ID and report per-model download progress,
loading, warmup, readiness, and failure. The Desktop managed layout uses
inference port 50051 and control port 50052.

`Shutdown` stops the node as a termination signal does: it withdraws the
offerings, sends the mDNS goodbye, keeps partial downloads for resumption,
and exits. Use it on Windows, where a detached process receives no console
signal. At each start, Lumi writes a new random token to `lumid.token` beside
the configuration file, readable only by the current user, and removes it on
exit. `Shutdown` requires the metadata `authorization: Bearer <token>` and
returns `PERMISSION_DENIED` otherwise. The read-only calls need no token.

```sh
grpcurl -plaintext -H "authorization: Bearer $(cat lumid.token)" \
  -import-path proto -proto lumi/control/v2/control.proto \
  127.0.0.1:50052 lumi.control.v2.Control/Shutdown
```

## Contract checks

`tools/home-native-sync.py /path/to/Lumen-SDK` copies the protocol and
contract files from an SDK checkout and rewrites the lock. With `--check`, it
changes nothing and exits with status 1 when a copy differs from the SDK.

The `rpc::contract_files` tests check the server against the copies:

- Every served contract has a contract file.
- Offerings carry exactly the attributes that their contract defines.
- `check_header` accepts exactly the params that the params schema accepts.
- Encoded results are valid response items.
- The copies match the lock.

To check a running node over the network, start it with its models loaded
and run the SDK's conformance command from an SDK checkout:

```sh
go run ./cmd/hn-conformance -addr 127.0.0.1:50051
```

## Go bindings and local integration

The SDK generates its own Home Native bindings. Generate the control-plane
bindings into the SDK from this checkout with
`tools/generate-go-proto.sh /path/to/Lumen-SDK`. The script first checks that
`home_native.proto` matches the SDK copy. It uses `protoc`, `protoc-gen-go`,
and `protoc-gen-go-grpc`.

Before the SDK is tagged, a local Go workspace can use the SDK and the Photos
`server` and `desktop` modules together. Keep the workspace file outside
the three checkouts. The managed Desktop installer also needs a release
catalog with published Lumi bundles before it can install the v2 server.
