"""plot horizontal route error."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parent
    with (folder / "trajectory.csv").open(newline="", encoding="utf-8") as source:
        samples = [
            (float(row["time_s"]), float(row["horizontal_plan_distance_m"]))
            for row in csv.DictReader(source)
        ]
    times, distances = np.asarray(samples).T
    travel = (times >= 7) & (times <= 38)
    rmse = np.sqrt(np.mean(distances[travel] ** 2))

    figure, axes = plt.subplots(figsize=(8, 4.2), layout="constrained")
    axes.plot(times, distances, color="#52647a", linewidth=1.6, label="Distance to planned route")
    axes.axvspan(7, 38, color="#deecf5", alpha=0.65, label="Travel window (7–38 s)")
    axes.hlines(rmse, 7, 38, color="#a84317", linestyle="--", label=f"Travel RMSE = {rmse:.3f} m")
    axes.set(
        title="Horizontal distance from the planned route",
        xlabel="Time after estimated liftoff (s)",
        ylabel="Distance to nearest point on plan (m)",
        ylim=(0, None),
    )
    axes.grid(axis="y", alpha=0.25)
    axes.legend(loc="upper left")
    figure.savefig(folder / "rmse.png", dpi=180)
    print(f"Horizontal route RMSE: {rmse:.4f} m ({travel.sum()} samples)")


if __name__ == "__main__":
    main()
