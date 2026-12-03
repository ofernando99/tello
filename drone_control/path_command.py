"""
Author: Oshanda Fernando
"""

import os
import time
import math
import threading
import matplotlib.pyplot as plt
from datetime import datetime

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from mapping.mapping import load_map
from path_planning.path_planner import plan_path
from drone_control.tello import Tello

def generate_instructions(path, cell_size, starting_angle):

    instructions = []
    heading = starting_angle + 90
    initial_heading = heading

    for i in range(len(path) - 1):

        current = path[i]
        next = path[i + 1]

        grid_x_change = next[0] - current[0]
        grid_y_change = next[1] - current[1]

        x_distance = grid_x_change * cell_size
        y_distance = grid_y_change * cell_size

        distance = round(math.sqrt(x_distance**2 + y_distance**2))
        angle = round(math.degrees(math.atan2(x_distance, y_distance)))

        turn = angle - heading
        
        # find the best turn direction (clockwise -, counterclockwise +)
        if turn > 180:
            turn = turn - 360
        elif turn < -180:
            turn = turn + 360

        #find the best movement direction
        if -90 < turn < 90:
            direction = "f"
            heading = angle

        elif turn == -90:
            direction = "r"
            turn = 0

        elif turn == 90:
            direction = "l"
            turn = 0

        else:
            direction = "b"
            turn = turn + 180 if turn < -90 else turn - 180
            heading = angle + 180 if angle < 0 else angle - 180
        
        instructions.append({"distance": distance, "angle": turn, "direction": direction})

    if abs(initial_heading - heading) <= 180 and abs(initial_heading - heading) != 0:
        turn = initial_heading - heading
        instructions.append({"distance": 0, "angle": turn, "direction": "s"})
    elif abs(initial_heading - heading) > 180 and abs(initial_heading - heading) != 0:
        turn = heading - initial_heading
        instructions.append({"distance": 0, "angle": turn, "direction": "s"})

    return instructions

def generate_commands(route):

    commands = []

    for segment in route:

        angle = segment["angle"]
        distance = segment["distance"]
        direction = segment["direction"]

        if direction == "s":
            if angle < 0:
                command = "cw " + str(abs(angle))
                command = command.strip()
                commands.append(command)

            elif angle > 0:
                command = "ccw " + str(abs(angle))
                commands.append(command)

        elif direction == "f":
            if angle < 0:
                command = "cw " + str(abs(angle))
                command = command.strip()
                commands.append(command)

            elif angle > 0:
                command = "ccw " + str(abs(angle))
                commands.append(command)

            command = "forward " + str(distance)
            commands.append(command)

        elif direction == "l":
            command = "left " + str(distance)
            commands.append(command)

        elif direction == "r":
            command = "right " + str(distance)
            commands.append(command)

        elif direction == "b":
            if angle < 0:
                command = "cw " + str(abs(angle))
                command = command.strip()
                commands.append(command)

            elif angle > 0:
                command = "ccw " + str(abs(angle))
                commands.append(command)

            command = "back " + str(distance)
            commands.append(command)

    return commands

def transform(occupancy_grid, path):
    transform = []
    rows = occupancy_grid.shape[0]
    for coordinate in path:
        transform.append((rows - 1 - coordinate[0], coordinate[1]))
    return transform

def plot_path(occupancy_grid, path):

    #plot the grid
    plt.imshow(occupancy_grid[::-1], cmap='binary', vmin=0, vmax=1)

    # Plot the path (x vertical y horizontal)
    y = [point[0] for point in path]
    x = [point[1] for point in path]

    plt.plot(x, y, marker="o")

    plt.scatter(x[0], y[0], color="green", label="Start", s=100) 

    plt.scatter(x[-1], y[-1], color="red", label="Destination", s=100)

    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.xlabel("Y")
    plt.ylabel("X")
    plt.title("Planned Drone Path")
    plt.legend()
    plt.axis("equal")
    plt.show()

class KeepAlive:
    def __init__(self, tello):
        self.alive = True
        self.lock = threading.Lock()
        self.tello = tello

    def __call__(self):

        ## get alive status
        with self.lock:
            alive = self.alive

        while alive:
            print("Living")
            self.tello.send_command("command")
            time.sleep(3)
            
            ## check if I need to keep living 
            with self.lock:
                alive = self.alive

        print("You killed me")

    def shutdown(self):
        print("Received Shutdown")
        with self.lock:
            self.alive = False

def navigation(cell_size, starting_angle, occupancy_grid, path):

    # converting path into ground cordinates frame
    print(path)
    path = transform(occupancy_grid, path)
    print(path)
    # Generate route
    route = generate_instructions(path, cell_size, starting_angle)
    # Generate sdk commands
    commands = generate_commands(route)

    #add takeoff
    commands.insert(0, "takeoff")
    #print commands
    print("-------Command sequence-------")
    for command in commands: print(command)
    #plot path
    plot_path(occupancy_grid, path)

    print("Connecting to Tello...")
    # Initialize Tello
    tello = Tello()
    start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Connection check, enter SDK mode
    tello.send_command("command")
    # battery level check
    tello.send_command("battery?")

    # Manual check before sending commands
    proceed = input("Start sending commands (y/n) : ")

    if proceed == "y":

        for command in commands:
            print("Sending command......")
            print(command)
            tello.send_command(command)

        # Save log
        log = tello.get_log()
        os.makedirs("log", exist_ok=True)
        log_filename = f"log/{start_time}.txt"

        with open(log_filename, "w") as out:
            for stat in log:
                stat.print_stats()
                out.write(stat.return_stats())

        print(f"Log saved to {log_filename}")

        return tello

    else:

        print("Existed without execution....")

def main():

    cell_size = 20
    starting_angle = 0

    map_path = input("Enter map path : ")
    margin_cm = input("Obstacle inflation margin in cm (Enter for none) : ")
    # load map
    occupancy_grid, start, destination = load_map(map_path, margin_cm)
    # plan path
    path = plan_path(occupancy_grid, start, destination, cell_size)
    # send commands to drone
    navigation(cell_size, starting_angle, occupancy_grid, path)

if __name__ == "__main__":
    main()