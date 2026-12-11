# GeoBIT_V2

**GeoBIT** is a Python software for Bayesian inversion of earthquake source
parameters from geodetic data. This release focuses on **non-planar fault
geometry and slip inversion** using InSAR, GNSS and levelling observations,
with a Sequential Monte Carlo (SMC) sampler.

## Key features

- **Non-planar fault geometry** with a fixed surface trace (top edge),
  parameterized by four geometry parameters `[D1, D2, S1, S2]` following the
  polynomial representation of Dutta et al. (2021). The fault is meshed into
  triangular patches with `makemesh_masterfault` in `src/geometry.py`.
- **Two ways of treating slip**
  - slip parameters jointly sampled with the geometry parameters
    (`posterior_a_nonplanar_source`), or
  - slip **analytically marginalized** ("slip-discarding" strategy,
    `posterior_a_nonplanar_source_sd` / `posterior_a_nonplanar_source_sd_i`):
    for each proposed geometry the optimal slip is solved by weighted linear
    least squares with a Laplacian smoothing regularization, so only the
    geometry and hyperparameters are sampled.
- **Sequential Monte Carlo (SMC) sampling** (`src/SMC_mpi.py`) with parallel
  Markov chains (joblib / multiprocessing), adaptive resampling and simulated
  annealing ("beta ladder"). A run can be resumed from any saved stage.
- **Flexible data handling**: InSAR (LOS), GNSS (E-N-U) and levelling
  displacements, each with its own data covariance matrix and a log-normal
  noise hyperparameter (`sigma`, sampled in log10 space). One `alpha`
  hyperparameter controls the strength of slip smoothing.
- **Two Green's function engines** (`green_flag`):
  - `1`: elastic half-space via the
    [cutde](https://github.com/tbenthompson/cutde) package, or
  - `2`: layered Earth model via a Pyrocko Green's function store
    (the store for Example 3, built with PSGRN/PSCMP, is shipped in
    `gf_store/`).
- **Moment magnitude prior** (optional) to constrain the total moment.

## Repository structure

```
GeoBIT_V2/
├── README.md
├── LICENSE
├── requirements.txt
├── src/                    # GeoBIT source code
│   ├── posteriors.py       # posterior functions (non-planar source etc.)
│   ├── foward_model.py     # Green's function calculators (cutde / Pyrocko store)
│   ├── geometry.py         # fault meshing (makemesh_masterfault etc.)
│   ├── SMC_mpi.py          # Sequential Monte Carlo sampler + AMH MCMC kernel
│   ├── AHM_mpi.py          # MPI workers spawned by SMC_mpi.py (mpiexec)
│   └── post_fun.py         # runtime artifact: overwritten by each example's
│                           #   pre_posterior.py before sampling (imported by
│                           #   AHM_mpi.py)
├── gf_store/
│   └── nepal_gf_new/       # Pyrocko GF store (PSGRN/PSCMP, layered model)
└── examples/
    ├── 01_synthetic_case_joint_geometry_slip/           # Example 1
    ├── 02_synthetic_case_geometry_slip_discarded/       # Example 2
    └── 03_Nepal_earthquake_geometry_slip_discarded/     # Example 3
```

## Requirements

Developed and tested with Python 3.8 (macOS); the package versions used for
the shipped examples are:

| package     | version    | purpose                                  |
|-------------|------------|------------------------------------------|
| numpy       | 1.24.4     | arrays                                   |
| scipy       | 1.10.1     | linear algebra, optimization             |
| matplotlib  | 3.7.2      | plots                                    |
| joblib      | 1.2.0      | parallel covariance computation in SMC   |
| utm         | 0.7.0      | lon/lat <-> UTM conversion               |
| mpi4py      | (any)      | MPI workers of the SMC sampler (AHM_mpi.py) |
| cutde       | 23.6.25    | half-space Green's functions (green_flag = 1) |
| pyrocko     | 2023.1.20  | Green's function store (green_flag = 2, Example 3) |

```bash
pip install -r requirements.txt
```

`cutde` and `pyrocko` are also available as conda packages
(`conda install -c conda-forge cutde pyrocko`).

An MPI implementation with `mpiexec` on the `PATH` is required (e.g. OpenMPI
or MPICH); the SMC sampler starts its Markov chains through
`mpiexec -n <num_cpu> python3 src/AHM_mpi.py`.

## Examples

Each example directory is a self-contained inversion project and contains:

- `Bayesian_inversion_main.py` — main script: parameter bounds, a quick test of
  the posterior function, sampling settings, and the SMC run;
- `pre_posterior.py` — definition of the posterior function: data files,
  Green's function settings and fault discretization;
- input data files (and covariance matrices);
- the **final stage of the reference sampling run** (posterior samples and
  figures).

> Directory names in the original development tree were
> `run_synthetic_case_a_nonplanr_souce_syncase1` (Example 1),
> `run_synthetic_case_a_nonplanr_souce_discarding_slip_syncase1` (Example 2) and
> `run_synthetic_case_a_nonplanr_souce_discarding_slip_Nepal_EQ` (Example 3).

### Example 1 — synthetic case, joint geometry + slip inversion

`examples/01_synthetic_case_joint_geometry_slip/`

- Fully Bayesian joint inversion of geometry and slip, following
  Wei et al. (2023).
- Synthetic GNSS data (`GNSS_data_syn_50_sites.txt`, 50 stations) generated
  for a curved fault (surface trace `surf_segment_XY_ori`).
- Slip (rake-parallel and rake-perpendicular components, 8 × 6 × 2 = 96
  parameters) is sampled together with the 4 geometry parameters, 1 `sigma`
  and 1 `alpha` (102 parameters in total).
- `green_flag = 1`: half-space Green's functions computed with cutde.
- Reference result: `sample1000_1000_v2/stage33/`.

### Example 2 — synthetic case, slip-discarding inversion (geometry only)

`examples/02_synthetic_case_geometry_slip_discarded/`

- Same synthetic setting as Example 1 but slip is **analytically
  marginalized** inside each posterior evaluation, so only 6 parameters are
  sampled: `[D1, D2, S1, S2, sigma, alpha]`.
- `green_flag = 1` (cutde half-space).
- Reference result: `sample_8_6_1000_10000/stage14/`.

### Example 3 — 2015 Nepal (Gorkha) earthquake, slip-discarding inversion

`examples/03_Nepal_earthquake_geometry_slip_discarded/`

- Real data: 3 ascending/descending InSAR tracks (T047, T048, T157, LOS
  displacements with covariance matrices) + GNSS displacements
  (`GNSSdisp_clear.txt`) covering the 2015 Mw 7.9 Gorkha earthquake.
- 9 sampled parameters: `[D1, D2, S1, S2, sigma1..sigma4, alpha]`
  (4 datasets → 4 sigma hyperparameters).
- `green_flag = 2`: Green's functions are evaluated with the Pyrocko store
  `gf_store/nepal_gf_new`, which was built with
  [PSGRN/PSCMP](https://pyrocko.org/docs/current/apps/fomosto/tutorial.html)
  using the 1-D layered velocity model in `Nepal_velo.txt`
  (this velocity file must stay consistent with the store, see
  `pre_posterior.py`).
- Reference results (final sampling stages):
  - `inversion_with_GF_store/taiyi_result/sample1000_100_v1/stage21/` —
    inversion **with** the Mw prior;
  - `inversion_with_GF_store/taiyi_result/sample1000_100_v2_no_Mw/stage22/` —
    inversion **without** the Mw prior.
- `forward_calc.py` + `calculate_data_fit.py` recompute the forward model and
  residuals for a given geometry parameter vector and write
  `*_obs_fwd_res.txt` files; the files for the solutions with and without the
  Mw prior are shipped next to the data.

## How to run an example

The scripts expect to be executed **inside the example directory**
(file paths in `pre_posterior.py` are relative to the working directory):

```bash
cd examples/02_synthetic_case_geometry_slip_discarded
python3 Bayesian_inversion_main.py
```

The main script has three sections:

1. **Parameter bounds** — lower/upper bounds (`par_LB`, `par_UB`) of the
   sampled parameters. The parameter vector is
   `[D1, D2, S1, S2, (slip parameters), sigma_1 ... sigma_Ndataset, alpha]`.
   `sigma` values are logarithmic (actual sigma = 10^sigma) and `alpha` is the
   log10 smoothing strength.
2. **Posterior test** — evaluates `post(x0)` once or twice at a chosen test
   vector `x0` so you can check that data and Green's functions load correctly
   before starting the (potentially long) sampling run.
3. **SMC sampling** — set
   ```python
   sm_save_path = 'sample1'   # output directory (a new 'stage*' subdir per stage)
   num_chains   = 10          # number of parallel chains
   num_steps    = 10          # MCMC steps per chain per stage
   num_cpu      = 1           # CPUs (num_chains / num_cpu must be an integer)
   ```
   Start with small values to test; the shipped reference runs used
   `num_chains = 1000` and `num_steps = 100`. The sampler writes one
   `stage*` directory per SMC stage under `sm_save_path`; to **resume a broken
   run**, uncomment the block at the bottom of the main script and point
   `sm_save_path` at the last stage.

## Non-planar geometry parameterization

For a fault with a fixed surface trace (top edge), the geometry is
parameterized by four coefficients (Dutta et al., 2021):

- `D1`, `D2` — coefficients of the linear dip function along strike;
- `S1`, `S2` — coefficients of the cubic polynomial term controlling the
  along-strike curvature of the fault surface.

Given the surface trace, the maximum depth (`maxdep`) and the number of
down-dip subdivisions (`disct_z`), `makemesh_masterfault` builds the
triangular mesh (`p, q, r`) used for the Green's function calculation and the
Laplacian smoothing operator.

## Data formats

Columns expected by `pre_posterior.py` (see the comments in the file):

- **InSAR** (LOS): `lon  lat  z(km)  east_unit_vector  north_unit_vector  up_unit_vector  los_disp(m)`
  (the `*_i` posterior variants convert lon/lat to UTM internally; a UTM-based
  variant uses x/y/z in km directly).
- **GNSS**: `lon  lat  z(km)  east_disp(m)  north_disp(m)  up_disp(m)`
- **Levelling**: `lon  lat  z(km)  up_disp(m)`

Covariance matrices are read from `.npy` files (one per dataset) and are
Cholesky-factorized internally.

## Output files

Each saved stage contains:

| file           | content                                             |
|----------------|-----------------------------------------------------|
| `allsamples`   | posterior samples (one column per parameter)        |
| `postval`      | posterior values of the samples                     |
| `beta`         | simulated-annealing beta ladder of the run          |
| `covsmpl`      | sample covariance used for the proposal             |
| `resmpl`       | resampling indices                                  |
| `stage`        | stage number                                        |
| `marginals.png`, `slipdistmean.png`, `*.fig` | result figures       |
| `G_com.txt`, `d_com.txt`, `m_solution.txt` (Example 3, final stage) | stacked weighted Green's matrix/data and the least-squares slip solution |
| `fault_geometry_gmt`, `fault_geometry_slip_gmt` (Example 3, final stage) | fault surface traces as GMT multi-segment files (lon lat pairs; the `-Z` segment attribute is the depth in km in `fault_geometry_gmt` and the slip in m in `fault_geometry_slip_gmt`). Both files contain the **identical geometry coordinates** — `fault_geometry_slip_gmt` is the same geometry file, only with slip attached for coloring |

## License

This project is released under the MIT License — see [LICENSE](LICENSE).

## Citation

This software supports the manuscript:

> Wei, G., et al. A Marginalized Bayesian Framework for Probabilistic
> Inversion of Non-Planar Fault Geometry From Dense Geodetic Data:
> Application to the 2015 Mw7.9 Gorkha Earthquake. Submitted to *Journal of
> Geophysical Research: Solid Earth* (manuscript in revision).

If you use GeoBIT in your research, please cite that paper (reference to be
finalized upon acceptance) and the Zenodo archive of this software:

- *[Zenodo DOI, e.g. https://doi.org/10.5281/zenodo.XXXXXXX]*

The non-planar fault parameterization follows:

- Dutta, R., Jónsson, S., & Vasyura-Bathke, H. (2021). Simultaneous Bayesian
  estimation of non-planar fault geometry and spatially-variable slip.
  *Journal of Geophysical Research: Solid Earth*, 126(7), e2020JB020441.
  https://doi.org/10.1029/2020JB020441

The fully Bayesian joint inversion of non-planar fault geometry, variable
slip, and data weighting (Example 1) follows:

- Wei, G., Chen, K., & Meng, H. (2023). Bayesian inversion of finite-fault
  earthquake slip model using geodetic data, solving for non-planar fault
  geometry, variable slip, and data weighting. *Journal of Geophysical
  Research: Solid Earth*, 128(2), e2022JB025225.
  https://doi.org/10.1029/2022JB025225
