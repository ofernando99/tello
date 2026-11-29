# Tello mocap

The three lab videos and manual camera marks reconstruct the drone's 3D flight using smoothed triangulation. The videos are aligned to estimated liftoff. [Trajectory](trajectory.csv) and [planned waypoints](planned.csv) are in metres. The [RMSE figure](rmse.png) shows 0.179 m of horizontal distance error relative to the registered route from 7 to 38 seconds.

From the Tello repo root, install dependencies with `python -m pip install -r requirements.txt`. Run `python mocap/analysis/reconstruct.py` to rebuild the datasets and then open `mocap/analysis/replay.html` to view the synchronized replay. Run `python mocap/analysis/plot_rmse.py` to redraw the figure or `python mocap/analysis/export_replay.py` to export the replay as a WebM.
