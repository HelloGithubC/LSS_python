"""Project-independent helpers for running Cobaya configurations."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

_LATEX_LABELS = {"omega_m": r"\Omega_m", "w": "w", "w0": r"w_0", "wa": r"w_a"}


def parameter_config(name: str, bounds: Sequence[float], fiducial: float) -> dict[str, object]:
    """Build one standard Cobaya parameter definition."""
    proposal, scale = (0.001, 0.001) if name == "omega_m" else (0.001, 0.005)
    config: dict[str, object] = {
        "prior": {"dist": "uniform", "min": float(bounds[0]), "max": float(bounds[1])},
        "ref": {"dist": "norm", "loc": float(fiducial), "scale": scale},
        "proposal": proposal,
    }
    if name in _LATEX_LABELS:
        config["latex"] = _LATEX_LABELS[name]
    return config


def build_cobaya_info(*, payload_path: Path, likelihood_class: object,
                      parameter_names: Sequence[str], priors: Mapping[str, Sequence[float]],
                      fiducial: Sequence[float], output_dir: Path, max_iterator: int,
                      converge_factor: float, omega_m_range: Sequence[float] | None = None,
                      w_range: Sequence[float] | None = None,
                      wa_range: Sequence[float] | None = None) -> dict[str, object]:
    """Build a standard Cobaya info dictionary for a file-backed likelihood."""
    params: dict[str, object] = {}
    for index, name in enumerate(parameter_names):
        bounds = priors[name]
        if name == "omega_m" and omega_m_range is not None:
            bounds = omega_m_range
        elif name in ("w", "w0") and w_range is not None:
            bounds = w_range
        elif name == "wa" and wa_range is not None:
            bounds = wa_range
        params[name] = parameter_config(name, bounds, fiducial[index])
    return {"params": params,
            "likelihood": {"chi2_like": {"external": likelihood_class, "data_path": str(payload_path)}},
            "sampler": {"mcmc": {"max_samples": max_iterator,
                                   "Rminus1_stop": converge_factor - 1.0,
                                   "drag": False, "proposal_scale": 1.0}},
            "output": str(output_dir / "cobaya")}


def payload_metadata_summary(payload: Mapping[str, object]):
    """Read common metadata fields from a payload mapping."""
    parameter_names = [str(name) for name in payload["parameter_names"]]
    fiducial = [float(value) for value in payload["fiducial_values"]]
    priors = {str(name): [float(bounds[0]), float(bounds[1])]
              for name, bounds in payload["parameter_priors"].items()}
    raw_pairs = payload.get("snap_ids_list", payload.get("pairs", []))
    pairs = tuple(tuple(int(value) for value in pair) for pair in raw_pairs)
    return pairs, parameter_names, fiducial, priors


def run_cobaya(info: dict, *, resume: bool = False, force: bool = False, debug: bool = False):
    """Run an already-built Cobaya configuration."""
    
    from cobaya.run import run as cobaya_run # pyright: ignore[reportMissingImports]
    return cobaya_run(info, resume=resume, force=force, debug=debug)
