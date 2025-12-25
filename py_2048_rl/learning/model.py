"""DQN Model using TensorFlow 2.x Keras API."""

import tensorflow as tf


# Model architecture constants
NUM_TILES = 16
NUM_ACTIONS = 4
HIDDEN_SIZES = [256, 256]

# Learning rate parameters
INIT_LEARNING_RATE = 1e-4
LR_DECAY_PER_100K = 0.98

# Weight initialization
WEIGHT_INIT_SCALE = 0.01


class DQNModel(tf.keras.Model):
  """Deep Q-Network model for 2048 game."""

  def __init__(self):
    """Initialize the DQN model with two hidden layers."""
    super().__init__()

    # First hidden layer (256 units)
    self.dense1 = tf.keras.layers.Dense(
        HIDDEN_SIZES[0],
        activation='relu',
        kernel_initializer=tf.keras.initializers.TruncatedNormal(stddev=WEIGHT_INIT_SCALE),
        bias_initializer='zeros',
        name='hidden0'
    )

    # Second hidden layer (256 units)
    self.dense2 = tf.keras.layers.Dense(
        HIDDEN_SIZES[1],
        activation='relu',
        kernel_initializer=tf.keras.initializers.TruncatedNormal(stddev=WEIGHT_INIT_SCALE),
        bias_initializer='zeros',
        name='hidden1'
    )

    # Output layer (4 Q-values for 4 actions)
    self.q_values_layer = tf.keras.layers.Dense(
        NUM_ACTIONS,
        activation=None,
        kernel_initializer=tf.keras.initializers.TruncatedNormal(stddev=WEIGHT_INIT_SCALE),
        bias_initializer='zeros',
        name='q_values'
    )

  def call(self, state_batch, training=False):
    """Forward pass through the network.

    Args:
      state_batch: A (batch_size, NUM_TILES) float tensor containing the state batch.
      training: Boolean indicating whether the model is in training mode.

    Returns:
      A (batch_size, NUM_ACTIONS) float tensor containing Q-values for each action.
    """
    x = self.dense1(state_batch)
    x = self.dense2(x)
    q_values = self.q_values_layer(x)
    return q_values

  def compute_loss(self, q_values, targets, actions):
    """Calculate the loss from Q-values, targets and actions.

    This method preserves the exact loss computation logic from the original TF 1.x code.

    Args:
      q_values: A (batch_size, NUM_ACTIONS) float tensor with computed Q-values.
      targets: A (batch_size,) float tensor with target Q-values for the actions taken.
      actions: A (batch_size,) int tensor with the actions taken.

    Returns:
      A scalar float tensor representing the mean squared error loss.
    """
    # Get Q-value predictions for the given actions
    # This logic is preserved from the original model.py:137-142
    batch_size = tf.shape(q_values)[0]
    q_value_indices = tf.range(0, batch_size) * NUM_ACTIONS + actions
    relevant_q_values = tf.gather(tf.reshape(q_values, [-1]), q_value_indices)

    # Compute mean squared error
    return tf.reduce_mean(tf.square(relevant_q_values - targets))
