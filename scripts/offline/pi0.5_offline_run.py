#!/usr/bin/env python3
"""Compatibility wrapper for the importable PI0.5 offline runner."""

from pi_cpp.offline.pi0_5_offline_run import main

if __name__ == "__main__":
    raise SystemExit(main())
