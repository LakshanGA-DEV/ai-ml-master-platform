"""Rebuild a workspace from a trusted local snapshot into a new profile."""

import argparse
import os
from contextlib import closing
from pathlib import Path
from .store import connect, initialize, require
from .workspace import import_data, read_snapshot


def recover(snapshot, destination):
    bundle = read_snapshot(snapshot)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = destination / "workspace.sqlite"
    initialize(path)
    with closing(connect(path)) as target:
        import_data(target, bundle, replace=True)
        require(
            target.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "Recovery integrity failure",
        )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("new_profile", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(recover(args.snapshot, args.new_profile))
