import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env.traffic_env import TrafficEnv
from agent_qlearning import QLearningAgent

env = TrafficEnv()

agents = {
    car.id: QLearningAgent(car.id)
    for car in env.cars
}

episodes = 200
collision_history = []


for ep in range(episodes):
    env.reset()
    collisions = 0
    done = False
    steps = 0

    while not done and steps < 50:
        states = {car.id: env.get_state(car) for car in env.cars}

        actions = {}
        for car in env.cars:
            actions[car.id] = agents[car.id].choose_action(states[car.id])

        for car in env.cars:
            env.apply_action(car, actions[car.id])

        env.step()

        collision = env.check_collision()
        if collision:
            collisions += 1

        next_states = {car.id: env.get_state(car) for car in env.cars}

        for car in env.cars:
            reward = env.get_reward(car, collision)
            agents[car.id].learn(
                states[car.id],
                actions[car.id],
                reward,
                next_states[car.id],
            )

        steps += 1
        if collision or all(c.done for c in env.cars):
            done = True

    collision_history.append(collisions)


    for agent in agents.values():
        agent.epsilon = max(0.05, agent.epsilon * 0.995)

    if ep % 20 == 0:
        print(f"Episode {ep} completed")

print("Step 5 training completed")
