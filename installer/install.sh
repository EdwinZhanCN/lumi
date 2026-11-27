#!/bin/sh
# Installs lumi and lumid on macOS (Apple Silicon) and Linux (x86-64, ARM64).
#
#   curl -fsSL https://lumi.lumilio.org/install.sh | sh
#
# LUMI_VERSION      a release tag such as v0.1.0 (default: the latest)
# LUMI_INSTALL_DIR  where the binaries go (default: ~/.lumi/bin)
# LUMI_NO_MODIFY_PATH=1  leaves the shell profile alone
set -eu

BASE="${LUMI_DOWNLOAD_BASE:-https://lumi.lumilio.org}"
DIR="${LUMI_INSTALL_DIR:-$HOME/.lumi/bin}"

say() { printf '%s\n' "$*"; }
fail() { printf 'lumi install: %s\n' "$*" >&2; exit 1; }

fetch() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "$1" -O "$2"
  else
    fail "needs curl or wget"
  fi
}

case "$(uname -s)" in
  Darwin)
    os=apple-darwin
    # A shell under Rosetta reports x86_64 on Apple Silicon.
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ]; then
      arch=aarch64
    else
      fail "macOS needs Apple Silicon; Intel Macs are not supported"
    fi
    ;;
  Linux)
    os=unknown-linux-gnu
    if ldd --version 2>&1 | grep -qi musl; then
      fail "needs glibc 2.35 or newer; musl systems such as Alpine are not supported"
    fi
    case "$(uname -m)" in
      x86_64 | amd64) arch=x86_64 ;;
      aarch64 | arm64) arch=aarch64 ;;
      *) fail "unsupported CPU $(uname -m)" ;;
    esac
    ;;
  *) fail "unsupported system $(uname -s); on Windows run: irm $BASE/install.ps1 | iex" ;;
esac
target="$arch-$os"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT INT TERM

version="${LUMI_VERSION:-}"
if [ -z "$version" ]; then
  fetch "$BASE/latest" "$tmp/latest" || fail "cannot reach $BASE"
  version="$(tr -d '[:space:]' < "$tmp/latest")"
fi
asset="lumi-$target.tar.gz"
say "Installing lumi $version for $target"
fetch "$BASE/download/$version/$asset" "$tmp/$asset" || fail "cannot download $asset of $version"
fetch "$BASE/download/$version/$asset.sha256" "$tmp/$asset.sha256" || fail "cannot download the checksum"

expected="$(cut -d ' ' -f 1 < "$tmp/$asset.sha256")"
if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$tmp/$asset" | cut -d ' ' -f 1)"
else
  actual="$(shasum -a 256 "$tmp/$asset" | cut -d ' ' -f 1)"
fi
[ "$expected" = "$actual" ] || fail "checksum mismatch for $asset"

tar -xzf "$tmp/$asset" -C "$tmp"
mkdir -p "$DIR"
for bin in lumi lumid; do
  # Renaming over the old file keeps a running lumid working.
  cp "$tmp/lumi-$target/$bin" "$DIR/.$bin.new"
  chmod 755 "$DIR/.$bin.new"
  mv -f "$DIR/.$bin.new" "$DIR/$bin"
done
say "Installed lumi and lumid to $DIR"

case ":$PATH:" in
  *":$DIR:"*) on_path=1 ;;
  *) on_path=0 ;;
esac
if [ "$on_path" = 0 ] && [ "${LUMI_NO_MODIFY_PATH:-0}" != 1 ]; then
  case "${SHELL:-}" in
    */zsh) profile="$HOME/.zshrc"; line="export PATH=\"$DIR:\$PATH\"" ;;
    */bash) profile="$HOME/.bashrc"; line="export PATH=\"$DIR:\$PATH\"" ;;
    */fish) profile="$HOME/.config/fish/conf.d/lumi.fish"; line="fish_add_path \"$DIR\"" ;;
    *) profile="$HOME/.profile"; line="export PATH=\"$DIR:\$PATH\"" ;;
  esac
  mkdir -p "$(dirname "$profile")"
  if ! grep -qsF "$DIR" "$profile"; then
    printf '\n# lumi\n%s\n' "$line" >> "$profile"
    say "Added $DIR to PATH in $profile; open a new terminal to use it"
  fi
fi

say ""
say "Run \`lumi\` to choose capabilities and start the node."
if pgrep -x lumid >/dev/null 2>&1; then
  say "lumid is running the old version; \`lumi restart\` switches to the new one."
fi
