import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env.traffic_env import TrafficEnv
from agent_qlearning import QLearningAgent

# ----------------------------
# 1. TRAIN AGENTS (FAST, NO GUI)
# ----------------------------
env = TrafficEnv()

agents = {
    car.id: QLearningAgent(car.id)
    for car in env.cars
}

episodes = 200

for ep in range(episodes):
    env.reset()
    done = False
    steps = 0

    while not done and steps < 50:
        states = {car.id: env.get_state(car) for car in env.cars}

        actions = {
            car.id: agents[car.id].choose_action(states[car.id])
            for car in env.cars
        }

        for car in env.cars:
            env.apply_action(car, actions[car.id])

        env.step()
        collision = env.check_collision()

        next_states = {car.id: env.get_state(car) for car in env.cars}

        for car in env.cars:
            reward = env.get_reward(car, collision)
            agents[car.id].learn(
                states[car.id],
                actions[car.id],
                reward,
                next_states[car.id]
            )

        steps += 1
        if collision or all(c.done for c in env.cars):
            done = True

    # decay exploration
    for agent in agents.values():
        agent.epsilon = max(0.05, agent.epsilon * 0.99)

# Freeze learning for demo
for agent in agents.values():
    agent.epsilon = 0.0

print("Training complete. Starting demo...")

# ----------------------------
# 2. LIVE DEMONSTRATION
# ----------------------------
env.reset()
plt.ion()
fig, ax = plt.subplots()

for step in range(80):
    ax.clear()

    # Roads
    ax.plot([50, 50], [0, 100], color="black", linewidth=2)
    ax.plot([0, 100], [50, 50], color="black", linewidth=2)

    # Intersection
    ax.add_patch(
        patches.Rectangle((45, 45), 10, 10, color="gray", alpha=0.3)
    )

    states = {car.id: env.get_state(car) for car in env.cars}
    actions = {
        car.id: agents[car.id].choose_action(states[car.id])
        for car in env.cars
    }

    for car in env.cars:
        env.apply_action(car, actions[car.id])

    env.step()

    # Draw cars
    for car in env.cars:
        if car.direction == "N":
            x, y = 48, car.position
            w, h = 4, 8
            color = "red"
        elif car.direction == "S":
            x, y = 52, 100 - car.position
            w, h = 4, 8
            color = "green"
        elif car.direction == "E":
            x, y = car.position, 48
            w, h = 8, 4
            color = "blue"
        else:  # W
            x, y = 100 - car.position, 52
            w, h = 8, 4
            color = "orange"

        ax.add_patch(patches.Rectangle((x, y), w, h, color=color))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_title("MARL Traffic Coordination — Version 2.0")

    plt.pause(0.3)

plt.ioff()
plt.show()
