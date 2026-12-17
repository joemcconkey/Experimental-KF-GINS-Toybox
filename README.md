# Project 4 filter extensions

Open `project4_experiments.ipynb` from this folder. Use a Jupyter Python kernel
with NumPy and Matplotlib installed. Put the original MATLAB repository's
`dataset1` folder here or point `dataset_dir` at it in the parameters cell.
The notebook expects `Leador-A15.txt`, `GNSS-RTK.txt`, and `truth.nav`.
If the nominal MATLAB `NavResult.nav` is available at the configured path,
the notebook also checks the nominal Python replay against that export.

Use **Run All** to reproduce both experiments. The notebook runs four full-rate
Dataset 1 replays, so allow several minutes. The `src` modules contain the
filter, stationary detector, metrics, and plotting functions. Only the notebook
launches the experiments.

## Results and figures

- `results_innovation/` contains position metrics and both GNSS innovation logs.
- `results_outages/` contains per-outage errors and reference speeds at ZUPT epochs.
- Each results directory also contains its figure. The notebook copies the
  same PDF and PNG to `figures/` for Overleaf.

The figures are gridless by default. In the parameters cell, set either title
to `None` to omit it. Set `show_grid = True` to show grids. Use
`figure_width_in` and `figure_font_size_pt` to control the physical figure
size and text size. A width of about `7.0` in suits a wide IEEE figure, while
`3.45` in is a typical single-column starting point. For actual report size,
choose the target width of the LaTeX insertion. Setting the width in the
notebook close to the width at which LaTeX inserts the figure keeps the
rendered point size close to the configured value.

Use the PDF for vector text and lines, or use the PNG when a raster file is
needed. Set `figure_formats = ("pdf",)` or `("png",)` for only one format.
To restyle plots after a run, rerun the parameters and the two cells that
score and plot the results. The four filter replays can stay in memory.

Example Overleaf insertion after uploading the exported PDF into `figures/`:

```latex
\includegraphics[width=\linewidth]{figures/innovation_downweighting_vertical_event.pdf}
```

## Experimental settings

The first experiment multiplies the GNSS covariance by the larger of one
and the normalized innovation squared divided by 11.344866730144373, the
99th percentile of chi-square with three degrees of freedom. Metrics are
reported for the full drive, GPS seconds 457175 through 457205, and the
remainder of the drive.

The second experiment suppresses GNSS observations for 60 seconds every
180 seconds after 180 seconds of normal aiding. Its second replay applies
zero-velocity updates at IMU-detector-positive 1 Hz epochs within each
outage. The detector uses two seconds of raw IMU data, divided into ten
blocks. Each update uses a zero NED velocity observation with a standard
deviation of 0.03 m/s per axis. Bold numbers in the plot identify outages
that received at least one zero-velocity update. The report reference is
used for scoring and retrospective speed checks.

The Dataset 1 Python filter is based on the GPL-3.0 upstream code from the
[i2Nav Group](https://github.com/i2Nav-WHU/KF-GINS-Matlab). See `LICENSE`.
