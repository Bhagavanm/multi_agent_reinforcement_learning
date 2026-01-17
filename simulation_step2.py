import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env.traffic_env import TrafficEnv
from agent_step2 import SimpleAgent

env = TrafficEnv()

agents = {
    car.id: SimpleAgent(car.id)
    for car in env.cars
}

plt.ion()
fig, ax = plt.subplots()

for step in range(80):
    ax.clear()

    # Roads
    ax.plot([50, 50], [0, 100], color="black", linewidth=2)
    ax.plot([0, 100], [50, 50], color="black", linewidth=2)
    ax.add_patch(patches.Rectangle((45, 45), 10, 10, color="gray", alpha=0.3))

    # Agent decisions
    for car in env.cars:
        state = env.get_state(car)
        action = agents[car.id].choose_action(state)
        env.apply_action(car, action)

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
        else:
            x, y = 100 - car.position, 52
            w, h = 8, 4
            color = "orange"

        ax.add_patch(patches.Rectangle((x, y), w, h, color=color))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_title("Step 2: Agents Making Decisions (No Learning)")

    if env.check_collision():
        ax.set_title(" Collision Detected!")
        plt.pause(1)
        break

    plt.pause(0.3)

plt.ioff()
plt.show()
