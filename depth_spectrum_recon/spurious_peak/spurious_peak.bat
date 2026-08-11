

@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/sto_test_10nm.npz SrTiO3.xyz 4 25 10 0.5 0.5 0.5 --scan_dim 32 --df -100
@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/sto_test_20nm.npz SrTiO3.xyz 4 50 10 0.5 0.5 0.5 --scan_dim 32 --df -100
@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/sto_test_30nm.npz SrTiO3.xyz 4 75 10 0.5 0.5 0.5 --scan_dim 32 --df -100


@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/gaas_test_10nm.npz GaAs.xyz 4 25 10 0.5 0.5 0.5 --scan_dim 32 --df -100
@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/gaas_test_20nm.npz GaAs.xyz 4 50 10 0.5 0.5 0.5 --scan_dim 32 --df -100
@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/gaas_test_30nm.npz GaAs.xyz 4 75 10 0.5 0.5 0.5 --scan_dim 32 --df -100



python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/si100_test_10nm_df_n150.npz Si100.xyz 4 18 7 0.0 0.0 0.0 --scan_dim 32 --df -150
python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/si100_test_20nm_df_n150.npz Si100.xyz 4 37 7 0.0 0.0 0.0 --scan_dim 32 --df -150
python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/si100_test_30nm_df_n150.npz Si100.xyz 4 54 7 0.0 0.0 0.0 --scan_dim 32 --df -150


@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/spinel_test_10nm.npz spinel.xyz 2 12 5 0.0 0.0 0.0 --scan_dim 32 --df -100
@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/spinel_test_20nm.npz spinel.xyz 2 24 5 0.0 0.0 0.0 --scan_dim 32 --df -100
@REM python depth_spectrum_recon/crystal_sweeps_engine.py depth_spectrum_recon/spurious_peak/sims/spinel_test_30nm.npz spinel.xyz 2 37 5 0.0 0.0 0.0 --scan_dim 32 --df -100



@REM python depth_spectrum_recon/crystal_sweeps_engine.py \
@REM     depth_spectrum_recon/spurious_peak/sims/output.npz \
@REM     STRUCTURE_FILE \
@REM     TILING \
@REM     THICKNESS \
@REM     Z0 \
@REM     X \
@REM     Y \
@REM     Z