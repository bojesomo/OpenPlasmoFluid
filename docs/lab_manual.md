# OpenPlasmoFluid laboratory manual: validating plasmonic nanofluid filters

OpenPlasmoFluid 0.7.0 · A. Bojesomo and Z. Said, United Arab Emirates University

A measurement protocol for testing the forward model against real nanofluids. Section numbers below are those referred to in the text and in the Supplementary Information of the paper.

## 1. Purpose

These measurements test the OpenPlasmoFluid forward model against real nanofluids, stage by stage, and provide measured target spectra for the benchmark. About 6 to 10 weeks of laboratory time for one researcher is expected for the core set (sections 2 to 5); section 6 can follow later.

The forward model predicts, for a given particle design, (1) single-particle absorption and scattering, (2) the ensemble average over a size distribution, (3) the total transmittance T and reflectance R of a water-filled glass channel of depth 2 to 20 mm at normal incidence, and (4) solar-weighted metrics. Published data have only tested step (1)-(2) for gold and silver spheres. The measurements below test:

| Model stage | Measurement that tests it | Section |
| --- | --- | --- |
| Particle optics of rods, plates, shells, doped oxides | Extinction of characterised colloids, with TEM histograms | 3, 4 |
| Ensemble averaging and concentration | Absolute extinction at known particle concentration (ICP-OES) | 3, 4 |
| Slab transport with glass walls | Integrating-sphere T and R of filled channels at 4 depths | 5 |
| Normal-incidence assumption | T at 0, 30, 45 and 60 degrees | 6 |
| Long-term validity (not modelled) | Spectra after ageing, heating and circulation | 6 |

The modelling side (Alabi Bojesomo) will run the model for every sample from the returned size histograms and concentrations, and compare. No modelling is needed from the laboratory side.

## 2. Materials

Aqueous colloids covering the five design families are needed; commercial citrate- or PVP-stabilised products are acceptable and preferred over synthesis, because their size distributions are narrow and documented. Record supplier, lot number, stabiliser and stated concentration for every bottle.

| Priority | Material | Family tested | Suggested specification | Why |
| --- | --- | --- | --- | --- |
| 1 | Au spheres | F1 | 20 nm and 60 nm diameter, OD 1 | anchor to the published comparison |
| 1 | Au nanorods | F3A | LSPR at about 650 nm and 800 nm (aspect ratio about 2.5 and 4) | tests the new spheroid model |
| 1 | SiO2@Au nanoshells | F2 | core about 120 nm, shell about 15 nm, LSPR 750-850 nm | core-shell series, NIR absorption |
| 1 | Water (ultrapure, 18.2 MOhm cm) | all | - | baseline for every measurement |
| 2 | Ag nanoplates | F3B | LSPR 650-900 nm | oblate spheroids |
| 2 | Ag spheres | F1 | 40 nm diameter | silver optical constants |
| 2 | ITO or ATO nanoparticle dispersion | F1, F4 | 10-30 nm, aqueous, 1-5 wt% | Drude parameters, NIR absorber |
| 3 | Cs\_xWO3 dispersion | F1, F3B | aqueous or transferable to water | NIR absorber, commercial window coatings |
| 3 | Cu2-xS nanocrystals | F1 | synthesis needed; aqueous transfer | high carrier density |
| 3 | Blends | F4 | mix two priority-1 colloids, e.g. Au rods + nanoshells, at known ratio | tests additivity (independent scattering) |

Dilution series: for every colloid, prepare stock and 3 dilutions spanning about 0.1 to 2 absorbance at the resonance in a 10 mm cuvette. The model assumes volume fractions of 1e-8 to 1e-4; record the dilution factor exactly (gravimetric preferred).

Hardware for section 5: glass channels (borosilicate or soda-lime float glass, 3-4 mm walls) with internal gaps of 2, 5, 10 and 20 mm. Demountable cells or commercial large-path cuvettes are acceptable; record wall thickness and glass type.

## 3. Particle characterisation

The model needs, per colloid, the particle size (and shape) distribution and the particle volume fraction. These are the inputs; the spectra in sections 4-5 are then predicted, not fitted.

1. **TEM.** At least 200 particles per sample from 3 or more grid regions. For spheres record diameter; for rods length and width; for plates edge length (or diameter) and thickness (tilted or edge-on images); for shells core diameter and total diameter. Return the per-particle measurements, not only the mean, and note the fraction of aggregates and off-shape particles (e.g. spheres in a rod batch).
2. **DLS and zeta potential.** Hydrodynamic diameter and polydispersity index, and zeta potential at the measurement pH, at 25 C. Used to check that the colloid is not aggregated when measured.
3. **Concentration by ICP-OES (or ICP-MS).** Digest a known volume in aqua regia (Au, Ag) or appropriate acid (ITO/ATO: HCl; W: alkaline fusion or HF-free method used in your lab). Report the element mass concentration in mg/L with the calibration uncertainty. Together with TEM volumes this gives the volume fraction.
4. **Doped oxides only: Drude parameters.** Measure extinction of a dilute dispersion over 300-2500 nm (section 4). The modelling side will fit plasma frequency and damping; if you have Hall or optical-film data on the same material, return it. Report the stated dopant level (Sn:In ratio, Sb:Sn ratio, Cs:W ratio).

Uncertainty: give the standard deviation of repeated preparations (n = 3 grids, 3 digests) for size and concentration.

## 4. Extinction spectroscopy

Instrument: UV-Vis-NIR double-beam spectrophotometer covering 300-2500 nm (PMT plus InGaAs/PbS detectors).

1. Use quartz (fused silica) cuvettes with 1 mm and 10 mm path. Water absorbs strongly beyond 1350 nm, so the 1 mm path is needed there.
2. Settings: 1 nm data interval (the model uses 10 nm; finer data are resampled), slit 2 nm in UV-Vis and 4-8 nm in NIR, record the detector and grating change wavelengths.
3. Baseline: ultrapure water in matched cuvettes in both beams. Also record water against air in each cuvette, so that the water absorption can be checked independently.
4. Measure each dilution (section 2) in triplicate, refilling the cuvette each time. Shake or invert gently before filling; record time from dilution to measurement.
5. Check linearity: absorbance divided by concentration should be constant across dilutions within 5%; report if not (indicates aggregation or scattering artefacts).
6. For strongly scattering samples (nanoshells, large particles), also measure total transmittance with the integrating-sphere accessory at the cuvette (section 5 set-up), because a standard spectrophotometer reports extinction, not absorption.

Result per sample: absorbance A(lambda) = -log10 T relative to water, for each path and dilution, with the standard deviation of the triplicates.

## 5. Filled-channel transmittance and reflectance

This is the most important new measurement: it tests the full model output (step 3) that no published data cover. The model output is the total hemispherical transmittance T and total reflectance R of the glass-fluid-glass stack at normal incidence.

Instrument: integrating sphere (60-150 mm, PTFE or Spectralon coated) on the UV-Vis-NIR spectrophotometer, 300-2500 nm.

1. **Empty and water references.** Measure T and R of each empty channel (air gap) and of each channel filled with ultrapure water, at every depth (2, 5, 10, 20 mm). These give the glass and water baselines that the model must also reproduce.
2. **Transmittance.** Channel at the sphere entrance port, beam at normal incidence, reference = open port (100%). Ensure the transmitted cone fits the port; for the 20 mm channel check by repeating with the channel moved 5 mm closer.
3. **Reflectance.** Channel at the exit port at 8 degrees incidence (standard geometry), specular included, calibrated against a certified diffuse reflectance standard; record the standard's certificate values.
4. **Fluids.** For each priority-1 and priority-2 colloid: at least two concentrations, chosen so that T at the resonance is between 0.2 and 0.8 at 10 mm depth; all four depths at one concentration.
5. **Repeats.** Three independent fillings per condition (empty, rinse 3x with water, refill). Report mean and standard deviation.
6. **Temperature.** Record fluid temperature (target 25 +/- 2 C).

Expected effort: about 4 depths x 2 concentrations x 6 fluids x 3 fillings x 2 (T, R), i.e. about 300 spectra, plus water and empty references.

Optional: inverse adding-doubling (IAD, Prahl) on the T, R pairs gives measured absorption and scattering coefficients; the modelling side can run it if the raw T and R, sample thickness and glass data are returned.

## 6. Angular incidence and stability

**Angular incidence (optional, after section 5).** Sunlight reaches a roof at oblique angles, but the model assumes normal incidence. Using a variable-angle sphere accessory or goniometer, measure T of the 10 mm channel with water and with two colloids at 0, 30, 45 and 60 degrees, unpolarised. This quantifies the error of the normal-incidence assumption.

**Stability.** A roof filter must keep its spectrum for months. For each priority-1 colloid at the section 5 concentration, repeat extinction (10 mm) and DLS:

| Test | Condition | Measure at |
| --- | --- | --- |
| Storage | 25 C, dark, sealed | 0, 1, 7, 30 days |
| Light | under a solar simulator or outdoor sun, in the 10 mm channel | 0, 1, 7 days |
| Heat | 60 C water bath | 0, 4, 24 h |
| Circulation | peristaltic pump loop through the channel, 30 min cycles | 0, 10, 50 cycles |
| Freeze-thaw (optional) | -10 C / 25 C | 0, 3 cycles |

Report the change in resonance wavelength, peak absorbance and DLS size, and any visible sediment or colour change. The model does not include ageing; these data define the conditions under which its predictions apply.

## 7. Data to return

One folder per sample, named `<material>_<shape>_<lot>`, containing plain-text files (CSV, comma-separated, header row, SI units stated in the header). Raw instrument files should be included as well.

| File | Columns or content |
| --- | --- |
| sample.yaml | supplier, lot, stabiliser, dopant ratio, preparation date, dilution factors, pH, temperature, operator |
| tem.csv | particle\_id, dimension\_1\_nm, dimension\_2\_nm, shape\_class (sphere/rod/plate/shell/aggregate) |
| dls\_zeta.csv | measurement\_id, z\_average\_nm, pdi, zeta\_mV, pH, time\_after\_prep\_h |
| icp.csv | element, mass\_conc\_mg\_L, uncertainty\_mg\_L, digestion method |
| extinction\_\<path>mm\_\<dilution>.csv | wavelength\_nm, absorbance\_rep1, absorbance\_rep2, absorbance\_rep3 |
| channel\_\<depth>mm\_\<conc>.csv | wavelength\_nm, T\_rep1..3, R\_rep1..3 (fractions, not %) |
| channel\_reference.csv | wavelength\_nm, depth\_mm, T\_empty, R\_empty, T\_water, R\_water |
| angular\_\<deg>.csv | wavelength\_nm, T (optional) |
| stability.csv | test, timepoint, peak\_nm, peak\_absorbance, dls\_nm, notes |
| instrument.yaml | spectrophotometer and sphere models, slit widths, detector change wavelengths, reflectance standard and certificate, glass type and wall thickness |

These files will be added to the benchmark as measured T1 targets (with the TEM and ICP data as the reference design) and deposited with the dataset under CC BY 4.0, with the laboratory contributors credited as data authors.

## 8. Safety and waste

Follow the host laboratory's risk assessment; the points below are reminders, not a substitute.

- Handle dry nanopowders (ITO, ATO, Cs\_xWO3, Cu2-xS) only in a fume hood or glovebox with nitrile gloves and eye protection; prefer purchasing aqueous dispersions to avoid powder handling.
- Aqua regia and other digestion acids: fume hood, acid-resistant gloves, face shield; prepare fresh and never store closed.
- Collect all nanoparticle-containing liquids and rinse water as heavy-metal or nanomaterial waste; do not pour down the drain. Silver and copper sulfide are toxic to aquatic life.
- Solar simulator and UV lamps: UV eye protection; heating baths: thermal gloves.
- Integrating-sphere and cuvette spills: wipe with water and dispose of wipes as nanomaterial waste.

Contact for modelling questions: Alabi Bojesomo. Questions on scope or priorities should be agreed with both authors before starting.
