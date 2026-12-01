"""Visible calibration adapter, mounted as a method for the official fold evaluator."""
from pathlib import Path
import runpy
import valuation

candidate = Path(valuation.__file__).resolve().parents[1]/'methods/main/forecaster.py'
forecast = runpy.run_path(str(candidate))['solve']


def solve(problem):
    expected = set(problem.holdout_ids)
    result = forecast(problem)
    if not isinstance(result, dict) or set(result) != expected:
        raise ValueError('DCF fold must return exactly the requested company IDs')
    return result
