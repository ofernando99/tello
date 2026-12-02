from mapping.mapping import load_map
from path_planning.path_planner import plan_path
from drone_control.path_command_go import generate_commands, generate_instructions, plot_path, transform
from object_tracking.tracking_flight import fly_and_track

def main():

    starting_angle = 0
    cell_size = 20
    speed = 20

    map_path = input("Enter map path : ")
    margin_cm = input("Obstacle inflation margin in cm (Enter for none) : ")
    # load map (inflated by margin_cm; empty means no inflation)
    occupancy_grid, start, destination = load_map(map_path, margin_cm=margin_cm)
    # plan path
    path = plan_path(occupancy_grid, start, destination, cell_size)
    if not path:
        print("No route found.")
        return
    flight_path = transform(occupancy_grid, path)
    route = generate_instructions(flight_path, cell_size, starting_angle)
    commands = generate_commands(route, speed)
    print("\n".join(["Planned flight commands", "takeoff", *commands, "land"]))
    plot_path(occupancy_grid, flight_path)
    if input("Start sending commands (y/n) : ").strip().lower() == "y":
        fly_and_track(commands, duration=None, headless=False)

if __name__ == "__main__":
    main()