#!/usr/bin/env python3
"""pytest through the CPU wrapper (which runs a Python file). usage: run_pytest.py TEST_DIR_OR_FILE [...]"""
import os
import sys

import pytest

os.environ["UPB_MODEL_TESTS"] = "1"
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
