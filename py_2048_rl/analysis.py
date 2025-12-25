"""Script to analyze a given model."""

import matplotlib.pyplot as plt
import tensorflow as tf

from py_2048_rl.game import play
from py_2048_rl.learning import learning
from py_2048_rl.learning.experience_collector import ExperienceCollector
from py_2048_rl.learning.model import DQNModel


def get_all_q_values(train_dir):
    """Play randomly, compute q-values for all states.

    Args:
      train_dir: Directory containing model checkpoints.

    Returns:
      List of all Q-values from collected experiences.
    """
    # Create model
    model = DQNModel()

    # Load checkpoint
    checkpoint = tf.train.Checkpoint(model=model)
    checkpoint.restore(tf.train.latest_checkpoint(train_dir)).expect_partial()

    # Collect experiences
    experiences = ExperienceCollector().collect(play.random_strategy, 100)

    # Get Q-values for all experiences
    all_q_values = []
    for experience in experiences:
        all_q_values += list(learning.get_q_values(model, experience.next_state))

    return all_q_values


def _analyze(train_dir):
    """Plot all Q-Values."""

    plt.hist(get_all_q_values(train_dir))
    plt.show()
