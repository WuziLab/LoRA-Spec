"""Run from the extracted data archive with Matplotlib installed."""

import runpy

for name in ("geometry", "method", "angles", "results", "sharing"):
    runpy.run_module("plot_" + name, run_name="__main__")
