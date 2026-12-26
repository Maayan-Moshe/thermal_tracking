"""Review a movie or benchmark appearance and flow on synthetic clocks."""

import argparse
from pathlib import Path

import av
from av import FFmpegError

from .data_io.editor import MovieReader, ReviewEditor
from .data_io.review import get_paths, get_review_report


def review_movie(config: str, override: str | None) -> bool:
    """Open the local reviewer and return whether to refresh the export."""
    try:
        from tkinter import TclError

        from .visualization.reviewer import run_reviewer
    except ImportError as error:
        raise ValueError(f"Interactive review requires Tk: {error}") from error
    paths = get_paths(Path(config).resolve(), override)
    print(f"Indexing {paths.movie.name} for review...")
    with av.open(str(paths.movie)) as source:
        editor = ReviewEditor(paths, MovieReader(source))
        try:
            return run_reviewer(editor)
        except TclError as error:
            raise ValueError(f"Cannot open the reviewer: {error}") from error


def main() -> None:
    """Export the review sequence or report a command-line error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON settings file")
    parser.add_argument("--input", help="Override with a held-out movie")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true",
                      help="Draw boxes and label shots interactively")
    mode.add_argument("--benchmark", action="store_true",
                      help="Run phases 2 and 3 on generated clock movies")
    mode.add_argument("--compare", action="store_true",
                      help="Compare detection methods on the input movie")
    mode.add_argument("--track", action="store_true",
                      help="Find and track a person automatically")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace generated results, never manual labels")
    args = parser.parse_args()
    try:
        if args.benchmark:
            if args.input is not None:
                parser.error("--benchmark uses generated clocks, not --input")
            try:
                from .data_io.benchmark import run_benchmark
            except ModuleNotFoundError as error:
                parser.error(f"{error}; install requirements-benchmark.txt")

            folder = run_benchmark(Path(args.config).resolve(), args.overwrite)
            print(f"Benchmark results: {folder}")
            return
        if args.compare:
            from .data_io.aerial import run_comparison

            report = run_comparison(Path(args.config).resolve(), args.input,
                                    args.overwrite)
            print(f"Method comparison: {report}")
            return
        if args.track:
            from .data_io.track import run_tracking

            report = run_tracking(Path(args.config).resolve(), args.input,
                                  args.overwrite)
            print(f"Tracking results: {report}")
            return
        if args.review:
            if not review_movie(args.config, args.input):
                return
            print("Exporting the saved labels and review frames...")
            args.overwrite = True
        report = get_review_report(args.config, args.input, args.overwrite)
    except (OSError, ValueError, FFmpegError) as error:
        parser.error(str(error))
    print(f"Review report: {report}")


if __name__ == "__main__":
    main()
