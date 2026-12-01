import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from datetime import datetime
import csv
import logging
import warnings
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="distributed.client",
)

plt.rcParams.update({
    "font.size": 14,  # base font size
    "axes.titlesize": 16,  # title size
    "axes.labelsize": 15,  # x and y labels
    "xtick.labelsize": 13,  # x tick labels
    "ytick.labelsize": 13,  # y tick labels
    "legend.fontsize": 13,  # legend
    "figure.titlesize": 18  # figure title
})

def destagger_xr(da, dim, new_dim_name):
    lower = da.isel({dim: slice(0, -1)})
    upper = da.isel({dim: slice(1, None)})

    upper = upper.assign_coords({dim: lower[dim]})

    return (0.5 * (lower + upper)).rename(
        {dim: new_dim_name}
    )

def load_data(file):
    ds = xr.open_dataset(
        file,
    )

    T = ds["T"]
    PH = ds["PH"]
    PHB = ds["PHB"]

    Z = (PH + PHB) / 9.81

    Z_destag = destagger_xr(Z, "bottom_top_stag", "bottom_top")

    theta = T + 300

    data_dict = {"Z": Z_destag, "theta": theta}

    logging.info(f"Loaded data from {file}")
    return data_dict

def make_vertical_profile(data_dict):
    west_east = data_dict["Z"].coords["west_east"]
    south_north = data_dict["Z"].coords["south_north"]

    Z = data_dict["Z"]

    mid_x = Z.sizes["west_east"] // 2
    mid_y = Z.sizes["south_north"] // 2

    Z = Z.isel(
        Time=0,
        west_east=mid_x,
        south_north=mid_y
    ).compute()
    theta = data_dict["theta"]

    # Compute the mean over time and horizontal dimensions
    theta_mean = theta.mean(dim=["Time", "west_east", "south_north"]).compute()

    return Z, theta_mean

def plot_vertical_profile(Z, theta_mean, figure_dir, file):
    plt.figure(figsize=(8, 6))
    plt.plot(theta_mean, Z)
    plt.xlabel("Potential Temperature (K)")
    plt.ylabel("Height (m)")
    plt.title(f"Vertical Profile of Potential Temperature - {file.name}")
    plt.grid()
    plt.savefig(
        figure_dir /
        f"vertical_profile_{file.parent.name}_{file.name}.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

def main( files, figure_dir):
    for file in files:
        logging.info(f"Processing file: {file}")
        data_dict = load_data(file)
        Z, theta_mean = make_vertical_profile(data_dict)
        plot_vertical_profile(Z, theta_mean, figure_dir, file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot vertical profile of potential temperature.")
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        required=True,
        help="List of data files to process."
    )
    parser.add_argument("--figure_dir", type=Path, required=True, help="Directory to save the figure.")

    args = parser.parse_args()
    main(args.files, args.figure_dir)