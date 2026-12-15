#!/usr/bin/env python3
"""Entry point that works under `python3 -I` (isolated mode adds no script directory)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from benchhost.cli import main

sys.exit(main())
