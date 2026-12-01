"""Run the BSCD-FSL classification episodes with top-1 and pair metrics.

Call from the repository root with the project venv, for example:
  .venv/Scripts/python.exe scripts/run_bscd_fsl.py --shots 5,20,50
"""
from benchmark_episode_runner import run


if __name__ == "__main__":
    run("bscd-fsl")
