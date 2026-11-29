"""No policy: simulate take-off, then replay hold or zero-action landing PD.

Run with isaaclab.sh -p. Each height/stretch launches an isolated Isaac process.
"""
from go2_land.cli import main

if __name__ == "__main__":
    main("check")
