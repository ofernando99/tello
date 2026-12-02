import time
import math
import threading
import matplotlib.pyplot as plt

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from mapping.mapping import load_map
from path_planning.path_planner import plan_path
from drone_control.path_command import transform, generate_instructions, generate_commands, plot_path
from DroneBlocksTelloSimulator.DroneBlocksSimulatorContextManager import DroneBlocksSimulatorContextManager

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

def simulation(cell_size, starting_angle, occupancy_grid, path, sim_key):

    # converting path into ground cordinates frame
    path = transform(occupancy_grid, path)
    # Generate route
    route = generate_instructions(path, cell_size, starting_angle)
    # Generate sdk commands
    commands = generate_commands(route)

    #add takeoff
    commands.insert(0, "takeoff")
    #add landing
    commands.append("land")
    #print commands
    print("-------Command sequence-------")
    for command in commands: print(command)
    #plot path
    plot_path(occupancy_grid, path)

    print("Connecting to DroneBlocks...")
    with DroneBlocksSimulatorContextManager(simulator_key=sim_key) as drone:
        for command in commands:
            print("Sending command......")
            print(command)
            command = command.split()
            if command[0] == "takeoff":
                drone.takeoff()
            elif command[0] == "land":
                drone.land()
            elif command[0] == "forward":
                drone.fly_forward(int(command[1]), 'cm')
            elif command[0] == "back":
                drone.fly_backward(int(command[1]), 'cm')
            elif command[0] == "left":
                drone.fly_left(int(command[1]), 'cm')
            elif command[0] == "right":
                drone.fly_right(int(command[1]), 'cm')
            elif command[0] == "cw":
                drone.yaw_right(int(command[1]))
            elif command[0] == "ccw":
                drone.yaw_left(int(command[1]))

def main():

    starting_angle = 0
    cell_size = 20

    map_path = input("Enter map path : ")
    margin_cm = input("Obstacle inflation margin in cm (Enter for none) : ")
    sim_key = input("Enter simulator key (visit : coding-sim.droneblocks.io) : ")
    # load map
    occupancy_grid, start, destination = load_map(map_path, margin_cm)
    # plan path
    path = plan_path(occupancy_grid, start, destination, cell_size)
    # send commands to drone
    simulation(cell_size, starting_angle, occupancy_grid, path, sim_key)

if __name__ == "__main__":
    main()