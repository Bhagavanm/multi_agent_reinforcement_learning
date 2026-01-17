from env.car import Car



ROAD_LENGTH = 100
INTERSECTION_START = 45
INTERSECTION_END = 55


class TrafficEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.cars = [
            Car("car_N", "N", 90),
            Car("car_S", "S", 90),
            Car("car_E", "E", 90),
            Car("car_W", "W", 90),
        ]

    def step(self):
        for car in self.cars:
            car.move()

    def check_collision(self):
        active = [c for c in self.cars if not c.done]
        if len(active) < 2:
            return False

        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                c1, c2 = active[i], active[j]
                if (
                    INTERSECTION_START <= c1.position <= INTERSECTION_END
                    and INTERSECTION_START <= c2.position <= INTERSECTION_END
                ):
                    return True
        return False

    def get_state(self, car):
        # Distance to intersection (binned)
        if car.position > 60:
            dist_bin = 2
        elif car.position > 30:
            dist_bin = 1
        else:
            dist_bin = 0

        # Is intersection occupied by any other car?
        intersection_occupied = 0
        for other in self.cars:
            if other.id != car.id:
                if 45 <= other.position <= 55:
                    intersection_occupied = 1
                    break

        # Is any other car close?
        nearest_close = 0
        for other in self.cars:
            if other.id != car.id:
                if abs(car.position - other.position) < 15:
                    nearest_close = 1
                    break

        return (dist_bin, intersection_occupied, nearest_close)


    def apply_action(self, car, action):
        if action == 0:      # Brake
            car.speed = 0
        elif action == 1:    # Maintain
            car.speed = 2
        elif action == 2:    # Accelerate
            car.speed = 4

    def get_reward(self, car, collision):
        if collision:
            return -100

        if car.done:
            return 20

        # Blocking behavior (car stopped while others are close to intersection)
        if car.speed == 0:
            for other in self.cars:
                if other.id != car.id:
                    if 45 <= other.position <= 55:
                        return -5

        # Mild congestion penalty
        close_cars = sum(
            1 for other in self.cars
            if other.id != car.id and abs(car.position - other.position) < 10
        )
        if close_cars > 0:
            return -2

        return 1

