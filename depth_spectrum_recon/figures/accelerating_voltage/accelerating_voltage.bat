@REM ---------------------------------------------------------------------------
@REM Accelerating-voltage series for the depth-spectrum figure.
@REM
@REM   Fe L2,3 ionization, single dopant in vacuum at z0 = 50 A.
@REM   Fixed 30 mrad aperture, so qmax = 30e-3/lambda grows with voltage:
@REM       80 keV  lam=0.04176  qmax = 0.718   2qmax = 1.437  1/A
@REM      120 keV  lam=0.03349  qmax = 0.896   2qmax = 1.791  1/A
@REM      200 keV  lam=0.02508  qmax = 1.196   2qmax = 2.392  1/A
@REM      300 keV  lam=0.01969  qmax = 1.524   2qmax = 3.048  1/A
@REM
@REM   scan_dim 64 over L = 16 A  ->  Q_Nyquist = 2.0 1/A.
@REM   NOTE: that is above 2qmax at 80 and 120 keV (alias-free), but BELOW 2qmax
@REM   at 200 keV (2.39) and 300 keV (3.05), so those two have folded content in
@REM   the bins above Q = 2.0.  Raise --scan_dim to 128 (Q_Ny = 4.0) for a fully
@REM   alias-free set at the cost of ~4 GB per npz.
@REM
@REM   contr left at the engine default (1.0 = keep all 27 channels).
@REM ---------------------------------------------------------------------------

@REM ---- simulations ----------------------------------------------------------
@REM python depth_spectrum_recon/vacuum_sweeps_engine.py depth_spectrum_recon/figures/accelerating_voltage/sims/80keV.npz  30.0  80000 50.0 --scan_dim 64 --Z 26 --n 2 --ell 1
@REM python depth_spectrum_recon/vacuum_sweeps_engine.py depth_spectrum_recon/figures/accelerating_voltage/sims/120keV.npz 30.0 120000 50.0 --scan_dim 64 --Z 26 --n 2 --ell 1
@REM python depth_spectrum_recon/vacuum_sweeps_engine.py depth_spectrum_recon/figures/accelerating_voltage/sims/200keV.npz 30.0 200000 50.0 --scan_dim 64 --Z 26 --n 2 --ell 1
@REM python depth_spectrum_recon/vacuum_sweeps_engine.py depth_spectrum_recon/figures/accelerating_voltage/sims/300keV.npz 30.0 300000 50.0 --scan_dim 64 --Z 26 --n 2 --ell 1

@REM ---- reconstruction + figure ---------------------------------------------
@REM   Q_min = q_min_mult / (lam * tentative_depth * qmax)
@REM         = q_min_mult / (alpha * tentative_depth)      [since qmax = alpha/lam]
@REM         = 1 / (0.030 * 50) = 0.667 1/A  --  the same at every voltage.
@REM   Add --estimate_separately for the real/imaginary split ("method 1").
python depth_spectrum_recon/figures/accelerating_voltage/accelerating_voltage_analysis.py --rho 1.0 --zero_pad 8 --window hann --z_axis_max 200 --tentative_depth 50 --q_min_mult 0.75 --z_peak_min 15 --z_plot -25 175
