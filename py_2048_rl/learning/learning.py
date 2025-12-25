"""Learning algorithms using TensorFlow 2.x."""

import sys
import os

import tensorflow as tf
import numpy as np

from py_2048_rl.game import play
from py_2048_rl.learning.experience_batcher import ExperienceBatcher
from py_2048_rl.learning.experience_collector import ExperienceCollector
from py_2048_rl.learning.model import DQNModel, INIT_LEARNING_RATE, LR_DECAY_PER_100K


STATE_NORMALIZE_FACTOR = 1.0 / 15.0


def run_inference(model, state_batch):
    """Run inference on a given state_batch.

    Args:
      model: The DQN model instance.
      state_batch: A (batch_size, 16) numpy array of states.

    Returns:
      A (batch_size, 4) numpy array of Q-values.
    """
    return model(state_batch, training=False).numpy()


def get_q_values(model, state):
    """Run inference on a single (4, 4) state matrix.

    Args:
      model: The DQN model instance.
      state: A (4, 4) numpy array representing the game state.

    Returns:
      A (4,) numpy array of Q-values for each action.
    """
    state_vector = state.flatten() * STATE_NORMALIZE_FACTOR
    state_batch = np.array([state_vector], dtype=np.float32)
    q_values_batch = model(state_batch, training=False).numpy()
    return q_values_batch[0]


def run_training(train_dir):
    """Run training using TensorFlow 2.x eager execution.

    Args:
      train_dir: Directory to save checkpoints and summaries.
    """
    resume = os.path.exists(train_dir) and len(os.listdir(train_dir)) > 0

    # Create model
    model = DQNModel()

    # Create learning rate schedule and optimizer
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=INIT_LEARNING_RATE,
        decay_steps=100000,
        decay_rate=LR_DECAY_PER_100K,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    # Checkpoint management
    checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model)
    manager = tf.train.CheckpointManager(checkpoint, train_dir, max_to_keep=5)

    if resume:
        checkpoint.restore(manager.latest_checkpoint)
        print(f"Resuming from step {optimizer.iterations.numpy()}")
    else:
        print("Starting new training:", train_dir)

    # TensorBoard summary writer
    summary_writer = tf.summary.create_file_writer(train_dir)

    # Experience collector and batcher
    experience_collector = ExperienceCollector()
    batcher = ExperienceBatcher(
        experience_collector,
        lambda state_batch: run_inference(model, state_batch),
        lambda state: get_q_values(model, state),
        STATE_NORMALIZE_FACTOR,
    )

    # Collect test experiences for evaluation
    test_experiences = experience_collector.collect(play.random_strategy, 100)

    # Training loop
    for state_batch, targets, actions in batcher.get_batches_stepwise():
        # Use GradientTape for training
        with tf.GradientTape() as tape:
            q_values = model(state_batch, training=True)
            loss = model.compute_loss(q_values, targets, actions)

        # Compute and apply gradients
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        current_step = optimizer.iterations.numpy()

        # Periodically save checkpoints and write summaries
        if current_step % 1000 == 0 and current_step != 0:
            manager.save()
            loss_value = write_summaries(
                model,
                batcher,
                test_experiences,
                summary_writer,
                current_step,
                lr_schedule(current_step).numpy(),
            )
            print(f"Step: {current_step}, Loss: {loss_value}")


def write_summaries(
    model, batcher, test_experiences, summary_writer, step, learning_rate
):
    """Write summaries by running the model on test_experiences.

    Args:
      model: The DQN model instance.
      batcher: The ExperienceBatcher instance.
      test_experiences: List of test experiences for evaluation.
      summary_writer: TensorBoard summary writer.
      step: Current training step.
      learning_rate: Current learning rate value.

    Returns:
      The computed loss value.
    """
    state_batch, targets, actions = batcher.experiences_to_batches(test_experiences)

    # Compute Q-values and loss on test set
    q_values = model(state_batch, training=False)
    loss = model.compute_loss(q_values, targets, actions).numpy()

    # Write summaries to TensorBoard
    with summary_writer.as_default():
        tf.summary.scalar("Loss", loss, step=step)
        tf.summary.scalar("Average Target", tf.reduce_mean(targets), step=step)
        tf.summary.scalar("Learning Rate", learning_rate, step=step)
        tf.summary.histogram("States", state_batch, step=step)
        tf.summary.histogram("Targets", targets, step=step)

    return loss
