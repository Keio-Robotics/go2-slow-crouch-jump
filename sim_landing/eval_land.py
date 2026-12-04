"""Evaluate landing checkpoints in isolated Isaac processes, one per height.

All metrics and optional whole-episode videos are finalized before os._exit(0),
without invoking the simulator shutdown path that can hang.
Use --handover_condition nominal or real-like for the fixed transfer checks;
the default randomized condition uses the training takeoff/delay ranges.
"""
from go2_land.cli import main

if __name__ == "__main__":
    main("eval")
