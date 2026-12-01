"""Run Meta Omnium classification episodes with top-1 and pair metrics.

Only image-classification splits are supported by this project. Segmentation,
keypoint estimation and regression require different model outputs and metrics.

Call from the repository root with the project venv, for example:
  .venv/Scripts/python.exe scripts/run_meta_omnium.py --shots variable,5
"""
from benchmark_episode_runner import run


if __name__ == "__main__":
    run("meta-omnium")
