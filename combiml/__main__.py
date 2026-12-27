import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combiml", description="CombiML")
    ap.add_argument("--cli", metavar="SETTINGS_JSON", help="run headless from a settings file")
    ap.add_argument("--selftest", action="store_true", help="quick end-to-end check")
    ap.add_argument("--full", action="store_true", help="with --selftest: more trials")
    ap.add_argument("--make-example", metavar="CSV", help="write a synthetic example dataset")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args(argv)

    if a.version:
        from . import __version__
        print(__version__)
        return 0
    if a.make_example:
        from .selftest import make_example_data
        print("Wrote", make_example_data(a.make_example))
        return 0
    if a.selftest:
        from .selftest import run_selftest
        return run_selftest(quick=not a.full)
    if a.cli:
        from .config import Config
        from .pipeline import Pipeline
        res = Pipeline(Config.load(a.cli)).run()
        print("Output folder:", res["run_dir"])
        return 0
    from .gui import main as gui_main
    gui_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
