"""Algorithms and strategies to play 2048 and collect experience."""

from py_2048_rl.game.game import Game, ACTION_NAMES

import numpy as np


# pylint: disable=too-many-arguments,too-few-public-methods
class Experience(object):
    """Struct to encapsulate the experience of a single turn."""

    def __init__(
        self,
        state,
        action,
        reward,
        next_state,
        game_over,
        not_available,
        next_state_available_actions,
    ):
        """Initialize Experience

        Args:
          state: Shape (4, 4) numpy array, the state before the action was executed
          action: Number in range(4), action that was taken
          reward: Number, experienced reward
          next_state: Shape (4, 4) numpy array, the state after the action was
              executed
          game_over: boolean, whether next_state is a terminal state
          not_available: boolean, whether action was not available from state
          next_state_available_actions: Available actions from the next state
        """
        self.state = state
        self.action = action
        self.reward = reward
        self.next_state = next_state
        self.game_over = game_over
        self.not_available = not_available
        self.next_state_available_actions = next_state_available_actions

    def __str__(self):
        return str(
            (
                self.state,
                self.action,
                self.reward,
                self.next_state,
                self.game_over,
                self.next_state_available_actions,
            )
        )

    def __repr__(self):
        return self.__str__()


def play(strategy, verbose=False, allow_unavailable_action=True):
    """Plays a single game, using a provided strategy.

    Args:
      strategy: A function that takes as argument a state and a list of available
          actions and returns an action from the list.
      allow_unavailable_action: Boolean, whether strategy is passed all actions
          or just the available ones.
      verbose: If true, prints game states, actions and scores.

    Returns:
      score, experiences where score is the final score and experiences is the
          list Experience instances that represent the collected experience.
    """

    game = Game()

    state = game.state().copy()
    game_over = game.game_over()
    experiences = []

    while not game_over:
        if verbose:
            print("Score:", game.score())
            game.print_state()

        old_state = state
        next_action = strategy(
            old_state,
            range(4) if allow_unavailable_action else game.available_actions(),
        )

        if game.is_action_available(next_action):
            reward = game.do_action(next_action)
            state = game.state().copy()
            game_over = game.game_over()

            if verbose:
                print("Action:", ACTION_NAMES[next_action])
                print("Reward:", reward)

            experiences.append(
                Experience(
                    old_state,
                    next_action,
                    reward,
                    state,
                    game_over,
                    False,
                    game.available_actions(),
                )
            )

        else:
            experiences.append(
                Experience(
                    state, next_action, 0, state, False, True, game.available_actions()
                )
            )

    if verbose:
        print("Score:", game.score())
        game.print_state()
        print("Game over.")

    return game.score(), experiences


def random_strategy(_, actions):
    """Strategy that always chooses actions at random."""
    return np.random.choice(actions)


def static_preference_strategy(_, actions):
    """Always prefer left over up over right over top."""

    return min(actions)


def highest_reward_strategy(state, actions):
    """Strategy that always chooses the action of highest immediate reward.

    If there are any ties, the strategy prefers left over up over right over down.
    """

    sorted_actions = np.sort(actions)[::-1]
    rewards = [Game(np.copy(state)).do_action(action) for action in sorted_actions]
    action_index = np.argsort(rewards)[-1]
    return sorted_actions[action_index]


def make_greedy_strategy(get_q_values, verbose=False):
    """Makes greedy_strategy."""

    def greedy_strategy(state, actions):
        """Strategy that always picks the action of maximum Q(state, action)."""
        q_values = get_q_values(state)
        if verbose:
            print("State:")
            print(state)
            print("Q-Values:")
            for action, q_value, action_name in zip(range(4), q_values, ACTION_NAMES):
                not_available_string = "" if action in actions else "(not available)"
                print("%s:\t%.2f %s" % (action_name, q_value, not_available_string))
        sorted_actions = np.argsort(q_values)
        action = [a for a in sorted_actions if a in actions][-1]
        if verbose:
            print("-->", ACTION_NAMES[action])
        return action

    return greedy_strategy


def make_epsilon_greedy_strategy(get_q_values, epsilon):
    """Makes epsilon_greedy_strategy."""

    greedy_strategy = make_greedy_strategy(get_q_values)

    def epsilon_greedy_strategy(state, actions):
        """Picks random action with prob. epsilon, otherwise greedy_strategy."""
        do_random_action = np.random.choice([True, False], p=[epsilon, 1 - epsilon])
        if do_random_action:
            return random_strategy(state, actions)
        return greedy_strategy(state, actions)

    return epsilon_greedy_strategy


import math


class MyTwentyFourtyEightAgent:
    TRACK = "TRACK1"

    def __init__(self):
        self.search_depth = 3
        self.weights = {
            "empty": 2.7,
            "monotonicity": 1.0,
            "smoothness": 0.1,
            "corner": 1000,
        }

    def act(self, obs: dict):
        """Decide the next action based on the current game state.

        This method is called at every step of the game and is the core decision-making
        function of the agent.

        Args:
            obs (dict): Game observation containing:
                - 'obs_str' (str): Text representation of the current game state.
                  Primary observation for text-based agents.

                - 'obs_image_str' (str): Base64-encoded PIL image of the game state.
                  Can be decoded for visual representation, crucial for vision-based agents.

                - 'game_info' (dict): Additional context with keys:
                    - 'prev_state_str' (str | None): Previous game state representation.
                      Useful for analyzing consequences of the last action.
                    - 'task_description' (str): Primary objective description for the game.

        Returns:
            str: Action to take. Valid actions: "up", "down", "left", "right"

        Example:
            >>> obs = {
            ...     'obs_str': 'Board of 2048 Games: \n'
            ...                '[0, 0, 0, 0] \n'
            ...                '[0, 0, 0, 2] \n'
            ...                '[2, 0, 0, 0] \n'
            ...                '[0, 0, 0, 0] \n'
            ...                'Score: 0',
            ...     'obs_image_str': '',
            ...     'game_info': {
            ...         'prev_state_str': None,
            ...         'task_description': 'Merge tiles to make a tile with the value of 2048'
            ...     }
            ... }
            >>> agent.act(obs)
            'left'
        """
        try:
            # Parse observation
            obs_str = obs.get("obs_str", "")
            board = self.parse_board(obs_str)

            # Adaptive depth: reduce when board gets full
            empty_count = self.count_empty_cells(board)
            depth = 4 if empty_count < 4 else 5

            # Run expectimax search
            _, best_move = self.expectimax(board, depth, is_max_node=True)

            # Fallback safety
            if best_move is None or best_move not in ["up", "down", "left", "right"]:
                return "left"

            return best_move
        except Exception:
            # Fallback in case of any error
            return "left"

    # === Board Parsing ===

    def parse_board(self, obs_str):
        """Extract 4x4 board from observation string."""
        board = []
        lines = obs_str.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                try:
                    row = eval(line)
                    if isinstance(row, list) and len(row) == 4:
                        board.append(row)
                except Exception:
                    continue

        # Ensure we have a 4x4 board
        if len(board) != 4:
            return [[0] * 4 for _ in range(4)]

        return board

    # === Utilities ===

    def deep_copy(self, board):
        """Create a deep copy of the board."""
        return [row[:] for row in board]

    def boards_equal(self, board1, board2):
        """Check if two boards are identical."""
        for i in range(4):
            for j in range(4):
                if board1[i][j] != board2[i][j]:
                    return False
        return True

    def get_empty_cells(self, board):
        """Return list of (row, col) coordinates where board[row][col] == 0."""
        empty = []
        for i in range(4):
            for j in range(4):
                if board[i][j] == 0:
                    empty.append((i, j))
        return empty

    # === Move Simulation ===

    def shift_left(self, board):
        """Compress tiles to the left (in-place)."""
        for i in range(4):
            nums = []
            for j in range(4):
                if board[i][j] != 0:
                    nums.append(board[i][j])
            board[i] = nums + [0] * (4 - len(nums))

    def shift_right(self, board):
        """Compress tiles to the right (in-place)."""
        for i in range(4):
            nums = []
            for j in range(4):
                if board[i][j] != 0:
                    nums.append(board[i][j])
            board[i] = [0] * (4 - len(nums)) + nums

    def rotate_left(self, board):
        """90 degree counter-clockwise rotation."""
        return [[board[j][i] for j in range(4)] for i in range(3, -1, -1)]

    def rotate_right(self, board):
        """270 degree counter-clockwise rotation."""
        b = self.rotate_left(board)
        b = self.rotate_left(b)
        return self.rotate_left(b)

    def move_left(self, board):
        """Move and merge tiles to the left."""
        board = self.deep_copy(board)

        # Initial shift
        self.shift_left(board)
        merged_score = 0

        # Merge cells
        for i in range(4):
            for j in range(3):
                if board[i][j] == board[i][j + 1] and board[i][j] != 0:
                    board[i][j] *= 2
                    merged_score += board[i][j]
                    board[i][j + 1] = 0

        # Final shift
        self.shift_left(board)
        return board, merged_score

    def move_right(self, board):
        """Move and merge tiles to the right."""
        board = self.deep_copy(board)

        # Initial shift
        self.shift_right(board)
        merged_score = 0

        # Merge cells
        for i in range(4):
            for j in range(3, 0, -1):
                if board[i][j] == board[i][j - 1] and board[i][j] != 0:
                    board[i][j] *= 2
                    merged_score += board[i][j]
                    board[i][j - 1] = 0

        # Final shift
        self.shift_right(board)
        return board, merged_score

    def move_up(self, board):
        """Move and merge tiles upwards."""
        board = self.deep_copy(board)
        board = self.rotate_left(board)
        board, score = self.move_left(board)
        board = self.rotate_right(board)
        return board, score

    def move_down(self, board):
        """Move and merge tiles downwards."""
        board = self.deep_copy(board)
        board = self.rotate_left(board)
        board, score = self.move_right(board)
        board = self.rotate_right(board)
        return board, score

    def simulate_move(self, board, direction):
        """Simulate a move and return the resulting board."""
        if direction == "left":
            new_board, _ = self.move_left(board)
        elif direction == "right":
            new_board, _ = self.move_right(board)
        elif direction == "up":
            new_board, _ = self.move_up(board)
        elif direction == "down":
            new_board, _ = self.move_down(board)
        else:
            return self.deep_copy(board)
        return new_board

    # === Heuristic Evaluation ===

    def count_empty_cells(self, board):
        """Count empty cells (value 0)."""
        count = 0
        for i in range(4):
            for j in range(4):
                if board[i][j] == 0:
                    count += 1
        return count

    def calculate_monotonicity(self, board):
        """Score based on monotonic arrangement of tiles."""
        totals = [0, 0, 0, 0]  # left, right, up, down

        # Check rows
        for i in range(4):
            current = 0
            next_idx = 1
            while next_idx < 4:
                while next_idx < 4 and board[i][next_idx] == 0:
                    next_idx += 1
                if next_idx >= 4:
                    break

                current_value = board[i][current] if board[i][current] != 0 else 0
                next_value = board[i][next_idx]

                if current_value != 0:
                    if current_value > next_value:
                        totals[0] += next_value - current_value
                    elif current_value < next_value:
                        totals[1] += current_value - next_value

                current = next_idx
                next_idx += 1

        # Check columns
        for j in range(4):
            current = 0
            next_idx = 1
            while next_idx < 4:
                while next_idx < 4 and board[next_idx][j] == 0:
                    next_idx += 1
                if next_idx >= 4:
                    break

                current_value = board[current][j] if board[current][j] != 0 else 0
                next_value = board[next_idx][j]

                if current_value != 0:
                    if current_value > next_value:
                        totals[2] += next_value - current_value
                    elif current_value < next_value:
                        totals[3] += current_value - next_value

                current = next_idx
                next_idx += 1

        return max(totals[0], totals[1]) + max(totals[2], totals[3])

    def calculate_smoothness(self, board):
        """Measure similarity of adjacent tiles."""
        smoothness = 0

        for i in range(4):
            for j in range(4):
                if board[i][j] != 0:
                    value = math.log2(board[i][j])

                    # Check right neighbor
                    if j < 3 and board[i][j + 1] != 0:
                        target_value = math.log2(board[i][j + 1])
                        smoothness -= abs(value - target_value)

                    # Check down neighbor
                    if i < 3 and board[i + 1][j] != 0:
                        target_value = math.log2(board[i + 1][j])
                        smoothness -= abs(value - target_value)

        return smoothness

    def get_max_tile_corner_score(self, board):
        """Reward max tile in corner position."""
        max_value = 0
        max_pos = None

        for i in range(4):
            for j in range(4):
                if board[i][j] > max_value:
                    max_value = board[i][j]
                    max_pos = (i, j)

        # Check if max tile is in a corner
        corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
        if max_pos in corners:
            return 1.0
        return 0.0

    def evaluate_board(self, board):
        """Combine all heuristics with weights."""
        empty_score = self.count_empty_cells(board) * self.weights["empty"]
        mono_score = self.calculate_monotonicity(board) * self.weights["monotonicity"]
        smooth_score = self.calculate_smoothness(board) * self.weights["smoothness"]
        corner_score = self.get_max_tile_corner_score(board) * self.weights["corner"]

        return empty_score + mono_score + smooth_score + corner_score

    # === Expectimax Search ===

    def expectimax(self, board, depth, is_max_node):
        """Expectimax search algorithm.

        Returns:
            tuple: (best_score, best_move)
        """
        # Base case: depth 0
        if depth == 0:
            return self.evaluate_board(board), None

        if is_max_node:
            # Agent's turn - maximize expected value
            best_score = -float("inf")
            best_move = None

            for direction in ["up", "down", "left", "right"]:
                new_board = self.simulate_move(board, direction)

                # Skip if move doesn't change board (invalid)
                if self.boards_equal(new_board, board):
                    continue

                # Recurse to chance node
                score, _ = self.expectimax(new_board, depth - 1, False)

                if score > best_score:
                    best_score = score
                    best_move = direction

            # Fallback if no valid moves
            if best_move is None:
                return self.evaluate_board(board), "left"

            return best_score, best_move

        else:
            # Chance node - calculate expected value
            empty_cells = self.get_empty_cells(board)

            # Terminal state check
            if len(empty_cells) == 0:
                return self.evaluate_board(board), None

            expected_score = 0
            cell_prob = 1.0 / len(empty_cells)

            for row, col in empty_cells:
                # 90% chance of 2, 10% chance of 4
                for tile_value, tile_prob in [(2, 0.9), (4, 0.1)]:
                    # Deep copy and place tile
                    new_board = self.deep_copy(board)
                    new_board[row][col] = tile_value

                    # Recurse to max node
                    score, _ = self.expectimax(new_board, depth - 1, True)

                    # Accumulate expected value
                    expected_score += cell_prob * tile_prob * score

            return expected_score, None
