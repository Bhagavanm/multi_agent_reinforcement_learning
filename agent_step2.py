import random

class SimpleAgent:
    def __init__(self, car_id):
        self.id = car_id

    def choose_action(self, state):
        # Random policy for now (no learning)
        return random.choice([0, 1, 2])
