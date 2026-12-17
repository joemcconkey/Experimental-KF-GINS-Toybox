"""Gridless by default with explicit physical width for LaTeX exports."""

from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

BASELINE_COLOR = "#cf502a"
MODIFIED_COLOR = "#175fa4"


@dataclass(frozen=True)
class FigureStyle:
    width_in: float
    font_pt: float
    grid: bool

    def __post_init__(self):
        if self.width_in <= 0 or self.font_pt <= 0:
            raise ValueError("Figure width and font size must both be positive.")

    def add_title(self, fig, title):
        if title:
            characters = max(12, int(self.width_in*72/(0.58*(self.font_pt+1))))
            fig.suptitle("\n".join(fill(line, width=characters) for line in title.splitlines()))

    def settings(self):
        return {
            "font.size": self.font_pt,
            "axes.labelsize": self.font_pt,
            "axes.titlesize": self.font_pt+1,
            "figure.titlesize": self.font_pt+1,
            "xtick.labelsize": self.font_pt,
            "ytick.labelsize": self.font_pt,
            "legend.fontsize": self.font_pt,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
        }

    def finish_axes(self, *panels):
        for panel in panels:
            panel.set_axisbelow(True)
            if self.grid:
                panel.grid(True, alpha=0.25, linewidth=0.5)
            else:
                panel.grid(False)
            panel.spines[["top", "right"]].set_visible(False)


def plot_innovation_event(time, errors, updates, center, half_width, title, style):
    event = np.abs(time-center) <= half_width
    event_updates = np.abs(updates[:, 0]-center) <= half_width
    relative = time[event]-center

    with mpl.rc_context(style.settings()):
        fig, (ax, weights) = plt.subplots(
            2, 1, figsize=(style.width_in, 3.6), sharex=True,
            height_ratios=(2.1, 1), layout="constrained",
        )
        ax.plot(relative, 100*errors["baseline"][event, 2], color=BASELINE_COLOR, label="Baseline")
        ax.plot(relative, 100*errors["downweighted"][event, 2], color=MODIFIED_COLOR,
                label="Downweighted GNSS")
        ax.set_ylabel("Down error [cm]")
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2,
                  columnspacing=1.0)
        gps_time = updates[event_updates, 0]-center
        multiplier = updates[event_updates, 2]
        weights.vlines(gps_time, 1, multiplier, color=MODIFIED_COLOR, linewidth=1)
        weights.scatter(gps_time, multiplier, color=MODIFIED_COLOR, s=10, zorder=3)
        weights.axhline(1, color="0.55", linewidth=0.75)
        weights.set(xlabel=f"Time from GPS epoch {center:.0f} [s]",
                    ylabel="GNSS covariance\nmultiplier",
                    xlim=(-half_width-0.3, half_width+0.3))
        style.finish_axes(ax, weights)
        style.add_title(fig, title)
    return fig


def plot_outage_errors(rows, title, style):
    indices = np.arange(1, len(rows)+1)
    with mpl.rc_context(style.settings()):
        fig, ax = plt.subplots(figsize=(style.width_in, 2.65), layout="constrained")
        ax.bar(indices-0.19, [row["baseline_peak_3d_m"] for row in rows], 0.38,
               color=BASELINE_COLOR, label="INS only")
        ax.bar(indices+0.19, [row["zupt_peak_3d_m"] for row in rows], 0.38,
               color=MODIFIED_COLOR, label="INS + zero-velocity updates")
        ax.set(xticks=indices, xlabel="Outage number", ylabel="Peak 3D position error [m]")
        for tick, row in zip(ax.get_xticklabels(), rows):
            if row["zupts"]:
                tick.set_fontweight("bold")
        if style.width_in < 5:
            ax.tick_params(axis="x", labelsize=0.8*style.font_pt)
        ax.margins(y=0.15)
        ax.legend(frameon=False, loc="upper right")
        style.finish_axes(ax)
        style.add_title(fig, title)
    return fig


def export_figure(fig, folders, basename, formats, dpi):
    destinations = list(dict.fromkeys(Path(folder).resolve() for folder in folders))
    if set(formats) - {"pdf", "png"}:
        raise ValueError("Figure formats must be 'pdf' and/or 'png'.")
    for folder in destinations:
        folder.mkdir(parents=True, exist_ok=True)
    working_dir = Path.cwd()
    for extension in formats:
        filename = f"{basename}.{extension}"
        source = destinations[0] / filename
        # Keep the saved page at the chosen physical width and embed TrueType text.
        with mpl.rc_context({"pdf.fonttype": 42, "savefig.bbox": None}):
            fig.savefig(source, dpi=dpi)
        print(f"Saved {source.relative_to(working_dir) if source.is_relative_to(working_dir) else source}")
        for folder in destinations[1:]:
            destination = folder / filename
            copyfile(source, destination)
            print(f"Saved {destination.relative_to(working_dir) if destination.is_relative_to(working_dir) else destination}")
