class Car:
    def __init__(self, car_id, direction, start_pos, speed=2):
        self.id = car_id
        self.direction = direction  # 'N', 'S', 'E', 'W'
        self.position = start_pos
        self.speed = speed
        self.done = False

    def move(self):
        if self.done:
            return

        self.position -= self.speed

        if self.position <= 0:
            self.done = True

