# This class keeps the moves the pirate has tried so the model can learn from them.
import numpy as np
import tensorflow as tf

class GameExperience(object):
    def __init__(self, model, target_model, max_memory=100, discount=0.95):
        self.model = model
        self.target_model = target_model
        self.max_memory = max_memory
        self.discount = discount
        self.memory = []
        self.num_actions = model.output_shape[-1]

    def remember(self, episode):
        # Drop the oldest move when the replay memory fills up.
        self.memory.append(episode)
        if len(self.memory) > self.max_memory:
            del self.memory[0]

    def predict(self, envstate):
        envstate = np.asarray(envstate, dtype=np.float32)
        if envstate.ndim == 1:
            envstate = np.expand_dims(envstate, axis=0)
        return self.model(envstate, training=False).numpy()[0]

    def sample(self, batch_size=32):
        # Pick random moves so the model isn't always training in the same order.
        idx = np.random.choice(len(self.memory), size=batch_size,
                               replace=len(self.memory) < batch_size)
        return [self.memory[i] for i in idx]

    def get_data(self, batch_size=32):
        if self.model is None or self.target_model is None:
            raise ValueError("Both the model and target model are needed.")
        batch = self.sample(batch_size)
        env_size = batch[0][0].shape[1]
        inputs = np.zeros((batch_size, env_size), dtype=np.float32)
        targets = np.zeros((batch_size, self.num_actions), dtype=np.float32)
        states = np.vstack([b[0] for b in batch])
        next_states = np.vstack([b[3] for b in batch])
        q_values = self.model(states, training=False).numpy()
        q_next = self.target_model(next_states, training=False).numpy()
        # Finished games use the final reward. Otherwise future rewards still count.
        for i, (state, action, reward, next_state, done) in enumerate(batch):
            inputs[i] = state
            targets[i] = q_values[i]
            if done:
                targets[i, action] = reward
            else:
                targets[i, action] = reward + self.discount * np.max(q_next[i])
        return inputs, targets
