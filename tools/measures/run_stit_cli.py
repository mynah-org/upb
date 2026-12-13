#!/usr/bin/env python3
"""Small worker-side entry point for the pinned STIT CLI."""
from __future__ import annotations

import sys

from stit.cli import main


raise SystemExit(main(sys.argv[1:]))
