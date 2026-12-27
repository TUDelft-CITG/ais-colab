"""
Command line interface. The modules in this package only handle arguments and
call into the library, which holds the computation and I/O.
"""
import logging
import sys
import warnings

import click

from .commands.behavior import behavior
from .commands.convert import convert
from .commands.events import events
from .commands.fairway import fairway
from .commands.render import analyze_passage, postprocess, preprocess, render
from .commands.speed_maps import speed_maps
from .commands.trajectory import trajectory

# Suppress specific, known-noisy warnings that don't indicate real problems
# for CLI users -- pandas/dask FutureWarnings about upcoming default changes
# this project doesn't control, and zarr's informational notices about its
# own format-spec status -- rather than blanket-suppressing every warning
# category (which would also hide genuine issues like RuntimeWarning for
# invalid numeric operations).
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*[Cc]onsolidated metadata.*")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


@click.group()
def cli():
    """
    AIS Visualization Pipeline CLI.
    """
    pass


for command in (render, postprocess, preprocess, analyze_passage, convert, trajectory, events, fairway, behavior, speed_maps):
    cli.add_command(command)
