"""Tests for Model."""

from py_2048_rl.learning.model import DQNModel

import tensorflow as tf

# pylint: disable=missing-docstring

def test_loss():
  """Test that the DQNModel compute_loss method works correctly."""
  model = DQNModel()

  q_values = tf.constant([[1, 2, 3, 0],
                          [4, 5, 6, 0],
                          [7, 8, 9, 0]], dtype=tf.float32)
  targets = tf.constant([4, 7, 12], dtype=tf.float32)
  actions = tf.constant([2, 1, 0], dtype=tf.int32)

  loss_value = model.compute_loss(q_values, targets, actions).numpy()

  # The relevant q values are [3, 5, 7], the differences from the targets are
  # [1, 2, 5], squared differences are [1, 4, 25], the sum of this is 30,
  # so the loss should be 30 / 3 = 10
  assert loss_value == 10
