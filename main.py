from pathlib import Path
from typing import Literal

import typer

from py_2048_rl.analysis import _analyze
from py_2048_rl.play_game import play_single_game, print_average_score
from py_2048_rl.learning import learning

app = typer.Typer()


@app.command()
def play(mode: Literal["single", "avg"], train_dir: Path):
    if mode == "single":
        play_single_game(train_dir)
    elif mode == "avg":
        print_average_score(train_dir)


@app.command()
def analyze(train_dir: Path):
    _analyze(train_dir)


@app.command()
def train(train_dir: Path):
    learning.run_training(str(train_dir))


if __name__ == "__main__":
    app()
