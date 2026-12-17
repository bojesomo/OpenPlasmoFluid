"""openplasmofluid: forward model and benchmark for plasmonic nanofluid spectral filters."""
__version__ = "0.7.1"
# Physics revision of the stored data. Bump when a change alters simulated spectra:
#   1 = v0.1-0.6 (quasi-static Gans spheroids, plates >= 2 nm thick)
#   2 = v0.7 (Kuwata spheroids with radiation damping, spheroid short semi-axes >= 2.5 nm,
#             canonical blend order, band-split absorbed power)
PHYSICS_REVISION = 2
