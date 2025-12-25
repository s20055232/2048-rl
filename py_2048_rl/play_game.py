"""Script to play a single game from a checkpoint."""

import numpy as np
import tensorflow as tf

from py_2048_rl.game import play
from py_2048_rl.learning import learning
from py_2048_rl.learning.model import DQNModel


def average_score(strategy):
    """Plays 100 games, returns average score."""

    scores = []
    for _ in range(100):
        score, _ = play.play(strategy, allow_unavailable_action=False)
        scores.append(score)
    return np.mean(scores)


def make_greedy_strategy(train_dir, verbose=False):
    """Load the latest checkpoint from train_dir, make a greedy strategy.

    Args:
      train_dir: Directory containing model checkpoints.
      verbose: Whether to print game details.

    Returns:
      A greedy strategy function.
    """
    # Create model
    model = DQNModel()

    # Load checkpoint
    checkpoint = tf.train.Checkpoint(model=model)
    checkpoint.restore(tf.train.latest_checkpoint(train_dir)).expect_partial()

    # Create greedy strategy using the loaded model
    greedy_strategy = play.make_greedy_strategy(
        lambda state: learning.get_q_values(model, state), verbose
    )

    return greedy_strategy


def play_single_game(train_dir):
    """Play a single game using the latest model snapshot in train_dir."""

    s, _ = play.play(
        make_greedy_strategy(train_dir, True), allow_unavailable_action=False
    )
    print(s)


def print_average_score(train_dir):
    """Prints the average score of 100 games."""

    print("Average Score: ", average_score(make_greedy_strategy(train_dir)))
