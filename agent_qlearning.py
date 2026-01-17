import random
from collections import defaultdict

class QLearningAgent:
    def __init__(self, agent_id, alpha=0.1, gamma=0.95, epsilon=1.0):
        self.id = agent_id
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = defaultdict(lambda: [0.0, 0.0, 0.0])  # 3 actions

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice([0, 1, 2])
        return self.q_table[state].index(max(self.q_table[state]))

    def learn(self, state, action, reward, next_state):
        best_next = max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error
