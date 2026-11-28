# Lumi

Lumi turns a computer on your network into a machine learning node for
[Lumilio Photos](https://github.com/EdwinZhanCN/Lumilio-Photos): semantic
search, person recognition, OCR, and species recognition, run locally. Photos
finds the node on the LAN by itself.

## Install

macOS (Apple Silicon) and Linux (x86-64, ARM64):

```sh
curl -fsSL https://lumi.lumilio.org/install.sh | sh
```

Windows (x86-64, ARM64), in PowerShell:

```powershell
irm https://lumi.lumilio.org/install.ps1 | iex
```

This installs `lumi` and `lumid` to `~/.lumi/bin`. Set `LUMI_VERSION=v0.1.0`
to install a specific release.

## Use

Run `lumi` to choose capabilities, a runtime (CPU, Metal, CUDA, or Vulkan),
and network settings, then apply. `lumid` downloads the models and serves
them; the status tab shows progress and logs.

| Command | |
|---|---|
| `lumi` | Configure and watch the node |
| `lumi start` · `stop` · `restart` | Control `lumid` |
| `lumi status` · `logs -f` | Show models and logs |
| `lumi apply --enable face --yes` | Configure without the interface |
| `lumi prune` | Delete models the configuration no longer uses |
| `lumi update` | Install the newest release and restart `lumid` |

## Build

```sh
cargo build --release -p lumi -p lumid
```

`rust-toolchain.toml` selects Rust nightly, and Cargo fetches the prebuilt
IREE runtime. Design notes and model details are in [`docs/`](docs/).

## License

[MIT](LICENSE)
