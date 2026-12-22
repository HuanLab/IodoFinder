"""Command-line entry point with concise errors and opt-in tracebacks."""
import argparse
import logging
from pathlib import Path
from . import __version__
from .config import RunConfig
from .pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recognize and annotate iodinated LC-MS/MS features")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", required=True, type=Path, help="JSON run configuration")
    parser.add_argument("--debug", action="store_true", help="Include exception tracebacks")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(levelname)s %(message)s")
    try:
        result = run(RunConfig.from_json(args.config))
    except Exception as exc:
        logging.error("%s", exc, exc_info=args.debug)
        return 1
    print(f"Predictions: {result.predictions}\nIodine features: {result.iodine_features}\nSummary: {result.summary}")
    return 0
