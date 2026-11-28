"""Copy the Home Native protocol and contract files from a Lumen SDK checkout.

usage: home-native-sync.py SDK_CHECKOUT [--check]

The SDK owns proto/home_native/v2/home_native.proto, the contract files
contracts/<id>.json, and contracts/common.json, which lists the attributes
that an offering of any contract may carry. Lumi keeps verbatim copies, and home-native.lock records
their SHA-256 values and the SDK revision they came from. The rpc tests check
the server against the copied contract files, and the copies against the lock.

With --check, nothing changes, and the script exits with status 1 when a copy
or the lock differs from the SDK checkout.
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROTO = "proto/home_native/v2/home_native.proto"
COMMON = "contracts/common.json"
LOCK = "home-native.lock"


def files(root):
    """The synced files under root, as sorted relative paths."""
    contracts = sorted(p.relative_to(root).as_posix() for p in root.glob("contracts/hn.*/*.json"))
    common = [COMMON] if (root / COMMON).is_file() else []
    return contracts + common + [PROTO]


def revision(sdk):
    """The SDK commit, with -dirty when the synced files have local changes."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(sdk), "rev-parse", "--short=12", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "-C", str(sdk), "status", "--porcelain", "--", PROTO, "contracts"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if changes else "")


def lock(sdk, paths):
    lines = [
        "# Written by tools/home-native-sync.py from the Lumen SDK. Do not edit.",
        f'sdk_revision = "{revision(sdk)}"',
        "",
        "[files]",
    ]
    for path in paths:
        digest = hashlib.sha256((sdk / path).read_bytes()).hexdigest()
        lines.append(f'"{path}" = "{digest}"')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sdk = args.sdk.resolve()
    wanted = files(sdk)
    if not (sdk / PROTO).is_file() or len(wanted) == 1:
        sys.exit(f"{sdk} is not a Lumen SDK checkout with contract files")
    present = [path for path in files(ROOT) if (ROOT / path).is_file()]
    stale = sorted(set(present) - set(wanted))
    changed = [p for p in wanted if not (ROOT / p).is_file() or (ROOT / p).read_bytes() != (sdk / p).read_bytes()]
    expected_lock = lock(sdk, wanted)
    current_lock = (ROOT / LOCK).read_text() if (ROOT / LOCK).is_file() else ""
    # The revision line may differ when only the SDK history moved on.
    lock_changed = current_lock.split("[files]")[-1] != expected_lock.split("[files]")[-1]

    if args.check:
        for path in changed:
            print(f"{path} differs from the SDK")
        for path in stale:
            print(f"{path} is not in the SDK")
        if lock_changed:
            print(f"{LOCK} does not list the SDK files")
        if changed or stale or lock_changed:
            print(f"run tools/home-native-sync.py {args.sdk}")
            sys.exit(1)
        print("in sync with the SDK")
        return

    for path in stale:
        (ROOT / path).unlink()
        print(f"removed {path}")
    for path in changed:
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_bytes((sdk / path).read_bytes())
        print(f"copied {path}")
    (ROOT / LOCK).write_text(expected_lock)
    print(f"wrote {LOCK}")


if __name__ == "__main__":
    main()
