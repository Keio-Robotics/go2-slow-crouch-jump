"""Evaluate landing checkpoints in isolated Isaac processes, one per height.

All metrics and optional whole-episode videos are finalized before os._exit(0),
without invoking the simulator shutdown path that can hang.
"""
from go2_land.cli import main

if __name__ == "__main__":
    main("eval")
