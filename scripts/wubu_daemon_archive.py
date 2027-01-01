#!/usr/bin/env python3
"""Collision-safe archive paths for wubu_daemon.sh rollback preservation."""
from __future__ import annotations

import os
import tempfile
import time


def archive_checkpoint_path(archive_dir, timestamp=None):
    """Reserve a unique replaced_<epoch>_<random>.wubu path in archive_dir."""
    os.makedirs(archive_dir, exist_ok=True)
    stamp = int(time.time() if timestamp is None else timestamp)
    fd, path = tempfile.mkstemp(
        prefix=f"replaced_{stamp}_", suffix=".wubu", dir=archive_dir
    )
    os.close(fd)
    return path
