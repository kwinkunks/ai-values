"""Tie each saved G-study fit to the data it was fitted to.

A fit is saved with a hash of its input data in the posterior's attributes (`data_sha1`): every interview's identity
(experiment, persona, run), question order, answer-option order and map position. Rescoring an answer or changing
the map changes the positions, and so the hash.

  cached(path, df, fit_fn)  load the fit if it matches df, else refit and save it (a stale fit is never reused)
  save(tr, path, df)        save a fresh fit with its data hash
  verify(path, df)          for code that reads a fit made elsewhere: stop if it was fitted to different data

Fits saved before this (the earlier-map studies: Phases 2 and 4, lineage, the pilot, order x persona) have no hash;
reading them only warns.
"""
import hashlib
import sys
from pathlib import Path

KEY = ["experiment_id", "system", "run_at"]
COLS = KEY + ["order", "option_order", "x", "y"]


def data_hash(df) -> str:
    d = df[COLS].sort_values(KEY, na_position="first")
    return hashlib.sha1(d.to_csv(index=False, float_format="%.10g", na_rep="").encode()).hexdigest()


def stored_hash(path: Path):
    import xarray as xr
    with xr.open_dataset(path, group="posterior") as ds:
        return ds.attrs.get("data_sha1")


def save(tr, path: Path, df) -> None:
    tr.posterior.attrs["data_sha1"] = data_hash(df)
    path.parent.mkdir(exist_ok=True)
    tr.to_netcdf(path)


def verify(path: Path, df) -> None:
    h = stored_hash(path)
    if h is None:
        print(f"warning: {path.name} has no data hash; can't check it matches the data", file=sys.stderr)
    elif h != data_hash(df):
        raise SystemExit(f"{path.name} was fitted to different data (answers rescored or the map changed). "
                         f"Refit it (delete it, or rerun its fit command).")


def cached(path: Path, df, fit_fn):
    """(trace, seconds): the saved fit if its data hash matches df, else a fresh fit, saved."""
    import arviz as az
    if path.exists():
        h = stored_hash(path)
        if h == data_hash(df):
            return az.from_netcdf(path), 0.0
        print(f"{path.name}: {'no data hash' if h is None else 'fitted to different data'}; refitting",
              file=sys.stderr)
    tr, secs = fit_fn()
    save(tr, path, df)
    return tr, secs
