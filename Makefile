.PHONY: help install test train play-single play-avg analyze clean lint format

# Default target
help:
	@echo "2048 Deep Q-Learning - Available Commands:"
	@echo ""
	@echo "  make install       - Install project dependencies using uv"
	@echo "  make test          - Run all tests"
	@echo "  make test-verbose  - Run all tests with verbose output"
	@echo "  make train         - Train the model (requires TRAIN_DIR)"
	@echo "  make play-single   - Play a single game (requires TRAIN_DIR)"
	@echo "  make play-avg      - Play 100 games and show average score (requires TRAIN_DIR)"
	@echo "  make analyze       - Analyze model Q-values (requires TRAIN_DIR)"
	@echo "  make clean         - Clean up Python cache files and build artifacts"
	@echo "  make lint          - Run code linting (if available)"
	@echo "  make format        - Format code (if available)"
	@echo ""
	@echo "Example usage:"
	@echo "  make train TRAIN_DIR=/tmp/my_training"
	@echo "  make play-single TRAIN_DIR=/tmp/my_training"

# Install dependencies
install:
	@echo "Installing dependencies with uv..."
	uv sync

# Run tests
test:
	@echo "Running tests..."
	uv run pytest py_2048_rl/

# Run tests with verbose output
test-verbose:
	@echo "Running tests with verbose output..."
	uv run pytest py_2048_rl/ -v

# Train the model
# Usage: make train TRAIN_DIR=/path/to/training/dir
train:
ifndef TRAIN_DIR
	@echo "Error: TRAIN_DIR is required"
	@echo "Usage: make train TRAIN_DIR=/path/to/training/dir"
	@exit 1
endif
	@echo "Starting training with TRAIN_DIR=$(TRAIN_DIR)..."
	uv run python -m py_2048_rl.learning $(TRAIN_DIR)

# Play a single game
# Usage: make play-single TRAIN_DIR=/path/to/training/dir
play-single:
ifndef TRAIN_DIR
	@echo "Error: TRAIN_DIR is required"
	@echo "Usage: make play-single TRAIN_DIR=/path/to/training/dir"
	@exit 1
endif
	@echo "Playing single game with model from $(TRAIN_DIR)..."
	uv run python -m py_2048_rl.play_game single $(TRAIN_DIR)

# Play 100 games and compute average score
# Usage: make play-avg TRAIN_DIR=/path/to/training/dir
play-avg:
ifndef TRAIN_DIR
	@echo "Error: TRAIN_DIR is required"
	@echo "Usage: make play-avg TRAIN_DIR=/path/to/training/dir"
	@exit 1
endif
	@echo "Playing 100 games and computing average score..."
	uv run python -m py_2048_rl.play_game avg $(TRAIN_DIR)

# Analyze model Q-values
# Usage: make analyze TRAIN_DIR=/path/to/training/dir
analyze:
ifndef TRAIN_DIR
	@echo "Error: TRAIN_DIR is required"
	@echo "Usage: make analyze TRAIN_DIR=/path/to/training/dir"
	@exit 1
endif
	@echo "Analyzing model Q-values from $(TRAIN_DIR)..."
	uv run python -m py_2048_rl.analysis $(TRAIN_DIR)

# Clean up cache and build artifacts
clean:
	@echo "Cleaning up Python cache files and build artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleanup complete!"

# Run linting (optional, if linter is configured)
lint:
	@echo "Running linter..."
	@if command -v ruff >/dev/null 2>&1; then \
		uv run ruff check py_2048_rl/; \
	elif command -v flake8 >/dev/null 2>&1; then \
		uv run flake8 py_2048_rl/; \
	else \
		echo "No linter found. Install ruff or flake8."; \
	fi

# Format code (optional, if formatter is configured)
format:
	@echo "Formatting code..."
	@if command -v black >/dev/null 2>&1; then \
		uv run black py_2048_rl/; \
	elif command -v ruff >/dev/null 2>&1; then \
		uv run ruff format py_2048_rl/; \
	else \
		echo "No formatter found. Install black or ruff."; \
	fi
