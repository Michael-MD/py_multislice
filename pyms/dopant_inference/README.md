# Defocused STEM-EELS inference

The [tutorial](../../Demos/Bayesian_dopant_depth.ipynb) fits the centre, radius,
and intensity of a dopant disk from one EELS spectrum image. The likelihood expects
raw counts shaped `(energy, row, column)` in the edge window. The background fit
uses an ascending energy axis in eV and the raw cube before windowing. The field
of view is `(height, width)` in angstroms. The model's `x0` is the row coordinate
and `y0` is the column coordinate. For multiple disks, `delta0` is the first radius
and subsequent `delta` parameters are positive radius increments.

For another spectrum image, supply its counts, energy axis, field of view,
pre-edge and edge windows, and convergence angle. Use a reference edge
template if you have one, or pass `background["edge_template"]` from the fit.
The radius gives distance from the focal plane. Use the focus and specimen
geometry to convert that distance to a depth relative to the surface.

The [paper](https://arxiv.org/html/2610.11053v1) describes the model and analysis.
`eels_model.py` is the published Figure 3 model from the
[Monash Bridges archive](https://doi.org/10.26180/34038999), which lists the
[MIT license](https://opensource.org/license/mit). `background.py` and
`inference.py` collect the original pre-edge fit,
priors, and spectral Poisson likelihood from the research scripts.

The tutorial fixture `Demos/Data/Si_L23_defocused_counts.npz` stores numeric arrays
and loads without pickle. It was generated from the archive's
`defocus_vol_extended_FOV_df-200A.npy` using `eels_synthetic_dose.ipynb` with
seed 7, 1,000 expected signal counts, a centre signal-to-background ratio of
1, 1 eV bins, and the Figure 3 field of view (30.0 by 34.64 angstroms).
The published simulation was sum-binned by four per axis before drawing noise.
