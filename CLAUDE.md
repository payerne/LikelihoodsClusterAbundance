# LikelihoodsClusterAbundance

Cluster abundance (cluster count) likelihoods for cosmology, with Super-Sample Covariance (SSC).

## Layout and what may be edited

```
Testing_likelihood_accuracy_with_PINOCCHIO/   # Payerne et al. (2023) — FROZEN, do not modify
Hybrid_likelihood_with_SSC/                   # Payerne et al. (2024) — FROZEN, do not modify
Full_unbinned_likelihood_with_SSC/            # new project: all new work goes here
```

- The two old projects are kept as published: do not edit, refactor or "fix" them. Read them freely,
  as reference for the physics and for existing implementations (abundance, covariance, SSC).
- Each project is self-contained: its own `modules/` (python modules) and `jobs/` (cluster job files).
  The new project follows the same layout. If it needs an old module, copy it into
  `Full_unbinned_likelihood_with_SSC/modules/` and adapt the copy; never import across projects.
- Generated files are ignored (`.gitignore`): `__pycache__/`, `.ipynb_checkpoints/`, `*.log`.
- Commit or push only when asked.

## Environment

- Runs on the CC-IN2P3 cluster, repo at `/pbs/throng/lsst/users/cpayerne/LikelihoodsClusterAbundance/`.
- Dependencies: numpy, scipy, matplotlib, [CCL](https://ccl.readthedocs.io) (`pyccl`), [PySSC](https://github.com/fabienlacasa/PySSC)
  (at `/pbs/throng/lsst/users/cpayerne/PySSC/`), healpy. CCL and PySSC may be missing locally: say so
  instead of claiming code was run.

## Coding style

The style is a mix: the physics vocabulary and class structure of the existing modules, with the
documentation and comment conventions of recent code.

### Structure
- **Classes where there is natural state**: a cosmology and tabulated grids reused by several
  computations (like `ClusterAbundance`, `Mapping`). Pattern: `set_cosmology(...)` to store the CCL
  objects, `compute_*` methods that **return** their result (and store it on `self` only when other
  methods reuse it).
- **Plain functions otherwise**: stateless computations (a likelihood for given inputs, a binning,
  a statistic), returning values.
- Module-level constants in capitals (e.g. fiducial cosmology, default grids).
- Real default values, not placeholders: `z_grid=None` or an actual grid, never `z_grid = 1`.
- Random numbers: `rng = np.random.default_rng(seed)`, passed around, never the global `np.random`.

### Docstrings: NumPy style
```python
def compute_N_th(z_grid, logm_grid, dN_dlogMdz_map):
    """Total predicted number of clusters, integral of the multiplicity map over log10(M) and z.

    Parameters
    ----------
    z_grid : numpy.ndarray
        (n_z,) redshift grid.
    logm_grid : numpy.ndarray
        (n_m,) log10(M / Msun) grid.
    dN_dlogMdz_map : numpy.ndarray
        (n_m, n_z) dN/dlog10M/dz on the grid (fsky included).

    Returns
    -------
    float
        N_th = int dz int dlog10M dN/dlog10M/dz
    """
```
- Every optional parameter ends with "The default is X.".
- Give array shapes, units (Msun, Mpc, h factors) and conventions in the docstring.
- Module docstring at the top: what the module computes, with the equations in plain text
  (e.g. `N_th = int dz int dlog10M dN/dlog10M/dz`), before any code.

### Comments
- Block headers `# --- what this block does ---`.
- Units in trailing comments (`# Mpc`, `# Msun/h`), and the *why* of non-obvious choices
  (grid sizes, approximations, numerical tricks).
- No commented-out code left behind: remove it (git keeps history).

### Naming (keep the physics names of the existing modules)
- Grids and samples: `z_grid`, `logm_grid` (log10 M), `z_sample`, `logm_sample`, `fsky`.
- Maps on the (logm, z) grid: shape `(len(logm_grid), len(z_grid))`, axis 0 = mass, axis 1 = redshift;
  names like `dN_dzdlogMdOmega`, `dN_dlogMdz_map`, `halo_bias_map`, `sigma2_map` (z × z).
- Counts: `Nth` (predicted), `Nobs` (observed).
- CCL objects: `cosmo`, `massdef`, `hmd` (halo mass function), `halo_bias`.
- Integrals with `np.trapz` over grids (mass first, `axis=0`, then redshift);
  interpolation with `scipy.interpolate.RectBivariateSpline(logm_grid, z_grid, map)`.
- Keyword arguments without spaces: `fsky=0.25`.

### Imports and paths
- Notebooks and jobs add the project's own `modules/` to `sys.path` once, at the top.
  Prefer a path built from the file's location over a hardcoded `/pbs/...` path; external
  libraries (PySSC) are added in one place.
- numpy as `np`, CCL as `ccl`, matplotlib as `plt`.

### Way of working
- Small, checkable steps; check each new piece in a notebook with plots
  (e.g. compare with the binned likelihood or with the old Hybrid implementation).
- Keep changes backward compatible when results already depend on the code (chains, tabulated grids).
