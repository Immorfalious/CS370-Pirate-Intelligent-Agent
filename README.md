# Pirate Intelligent Agent

This is my Pirate Intelligent Agent project from CS 370 at SNHU. The goal was to train a pirate to move through a maze and find the treasure using deep Q-learning.

## How it works

The pirate can move up, down, left, or right through the open spaces in the maze. The agent earns rewards for reaching the treasure and gets penalties for running into walls, taking invalid moves, or wandering around too much. During training, it tries different moves and uses what it learns to make better choices.

The notebook uses a neural network to estimate which move to take next. It also keeps track of past moves so the model can train on previous experiences.

## Project files

- `Vasquez_Gabriel_ProjectTwo.ipynb` is the main notebook with the deep Q-learning code, training loop, and game checks.
- `TreasureMaze.py` handles the maze, the pirate's movement, and the reward system.
- `GameExperience.py` stores experiences and prepares batches for training the model.

## Running it

You'll need Python and Jupyter, along with NumPy, TensorFlow, Matplotlib, and IPython. Install the packages in `requirements.txt`, open the notebook in Jupyter, and run the cells in order. Keep the two Python files in the same folder as the notebook so the imports work.

Training can take a while depending on your computer. The notebook includes saved output from an earlier run, but that run was interrupted before it showed a full training result. I haven't rerun the entire training process for this GitHub copy.

## CS 499 plans

I'm also using this project for the algorithms and data structures part of my capstone. I plan to add breadth-first search so I can compare a straightforward shortest-path approach with the original learning-based agent. That change isn't part of this version yet.
