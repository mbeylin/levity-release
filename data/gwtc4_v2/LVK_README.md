# Remarks

1. Result-file naming convention changes between v1 and v2:
   v1: {tool}_{analysis}.json                    e.g. gwcosmo_dark_LCDM_multipop.json
   v2: label_result_{tool}_PROD_{analysis}.json  e.g. label_result_gwcosmo_PROD_dark_LCDM_multipop_eps1.json

2. Analyses that are NEW in v2 (absent from v1):
   - icarogw: spectral_LCDM_multipop_spin, dark_LCDM_multipop_eps1_spin
   - gwcosmo: spectral_Xi0CDM_multipop_narrow, spectral_cMCDM_multipop_narrow,
              dark_Xi0CDM_multipop_eps1_narrow, dark_cMCDM_multipop_eps1_narrow
   - GW170817_H0_posterior (new dedicated group in file analysis_file_mapping.json)

3. Analyses present in v1 but NOT provided in v2:
   - icarogw: spectral_wCDM_multipop
   - H0_dark_combined (multi-event combination)
   - H0_spectral_combined (multi-event combination)
   These are not part of the v2 data release. They can be recomputed by the user from the
   provided chains if needed.

# Some functions and common data

## Mapping between analysis names and result files

This json file defines the mapping between analysis names and the result files contained in this version of the data release (tool, analysis name, filename, size, and md5 for each entry). It replaces `results_paths.json` of the v1.

File:

analysis_file_mapping.json (b92b3ae5a69b64718daea9ff4d223308)

# Reading gwcosmo results

## Spectral sirens

### label_result_gwcosmo_PROD_spectral_LCDM_PLP.json (6424e7ec9def3a5e96ee1c6e91f8ffe1)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 137 BBHs
- power-law plus peak mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from a uniform in comoving distribution (spectral sirens).

### label_result_gwcosmo_PROD_spectral_LCDM_MLTP.json (a72c422f9efa585f4b80177e3345fb26)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 137 BBHs
- multipeak mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from a uniform in comoving distribution (spectral sirens).

### label_result_gwcosmo_PROD_spectral_LCDM_multipop.json (4bc4630ac70603298aff37a4e8781930)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from a uniform in comoving distribution (spectral sirens).

### label_result_gwcosmo_PROD_spectral_Xi0CDM_multipop.json (8da90ec4b3ecc21c318c03f74f723adc)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: Xi0 model
- redshift prior from a uniform in comoving distribution (spectral sirens).

### label_result_gwcosmo_PROD_spectral_cMCDM_multipop.json (7f47ba7fbb846fbe14632b0ce51c2886)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: cM model
- redshift prior from a uniform in comoving distribution (spectral sirens).

### label_result_gwcosmo_PROD_spectral_Xi0CDM_multipop_narrow.json (4d64eca996e95717041ad860cec9de07)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: Xi0 model (with narrow priors on $H_0$ [65,77])
- redshift prior from a uniform in comoving distribution (spectral sirens).

### label_result_gwcosmo_PROD_spectral_cMCDM_multipop_narrow.json (0373ffc1f97398c9d78298877c9787ff)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: cM model (with narrow priors on $H_0$ [65,77])
- redshift prior from a uniform in comoving distribution (spectral sirens).

## Dark sirens

### label_result_gwcosmo_PROD_dark_LCDM_PLP_eps1.json (b3fc8331c3489a84d0355f0bdb6410c3)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 137 BBHs
- power-law plus peak mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

### label_result_gwcosmo_PROD_dark_LCDM_MLTP_eps1.json (33ff34e8b61c70e9561ffafc40088494)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 137 BBHs
- multipeak mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

### label_result_gwcosmo_PROD_dark_LCDM_multipop_eps1.json (58cc2b5f5c0ebd47abb5de7c725d29d1)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

### label_result_gwcosmo_PROD_dark_LCDM_multipop_eps0.json (85b5a20387cc5c627d23b853547c5b02)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- general relativity
- redshift prior from the GLADE+ catalog using uniform luminosity weights (dark sirens).

### label_result_gwcosmo_PROD_dark_Xi0CDM_multipop_eps1.json (cf5bc7e789c090b47b1e5fdaf176c41d)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: Xi0 model
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

### label_result_gwcosmo_PROD_dark_cMCDM_multipop_eps1.json (66079eeee3ac61ced287b63fd81f2c08)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: cM model
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

### label_result_gwcosmo_PROD_dark_Xi0CDM_multipop_eps1_narrow.json (55d8de8e45aabb749087273b1c658705)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: Xi0 model (with narrow priors on $H_0$ [65,77])
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

### label_result_gwcosmo_PROD_dark_cMCDM_multipop_eps1_narrow.json (7952922f70a0ac810055e9e3bf9a7ffb)

This file contains the posteriors of the hyper parameters, for the gwcosmo analysis:
- 141 CBCs
- FULLPOP-4.0 mass model
- Madau & Dickinson like merger rate model
- flat Lambda-CDM cosmology
- modified gravity: cM model (with narrow priors on $H_0$ [65,77])
- redshift prior from the GLADE+ catalog using weights proportional to the galaxy luminosities (dark sirens).

# Reading icarogw results

## Spectral sirens

### label_result_icarogw_PROD_spectral_LCDM_PLP.json (d804dad022fdd4b50597d22a30a02b5b)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 137 BBHs
- Spectral sirens
- power-law plus peak mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity

### label_result_icarogw_PROD_spectral_LCDM_MLTP.json (1e0f0d811e59aed5965d9e3e1e63b2c3)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 137 BBHs
- Spectral sirens
- multipeak mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity

### label_result_icarogw_PROD_spectral_LCDM_multipop.json (0db46bd62e510e182965695370057eb2)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity

### label_result_icarogw_PROD_spectral_LCDM_multipop_Om0.json (2ee95ea1c9190a92d63979f2e5427190)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology with varying $\Omega_{m,0}$
- Madau & Dickinson like merger rate model
- general relativity

### label_result_icarogw_PROD_spectral_Xi0CDM_multipop.json (6e353163a6de11efce8a40ad7bdeff1a)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- modified gravity: Xi0 model
- Madau & Dickinson like merger rate model

### label_result_icarogw_PROD_spectral_cMCDM_multipop.json (9730571df7564b457f2927da1ab61791)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- modified gravity: cM model
- Madau & Dickinson like merger rate model

### label_result_icarogw_PROD_spectral_Xi0CDM_multipop_narrow.json (ee2929568051434d738418dfa2c930b2)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- modified gravity: Xi0 model (with narrow priors on $H_0$ [65,77])
- Madau & Dickinson like merger rate model

### label_result_icarogw_PROD_spectral_cMCDM_multipop_narrow.json (8d7c89de6e8c144355c51828b82e310b)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- modified gravity: cM model (with narrow priors on $H_0$ [65,77])
- Madau & Dickinson like merger rate model

### label_result_icarogw_PROD_spectral_LCDM_multipop_spin.json (822287de3db30be7729f41fdc5516967)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Spectral sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- variant including spin modelling

## Dark sirens

### label_result_icarogw_PROD_dark_LCDM_PLP_eps1.json (0342282c8808850d0509b24341c3ea4d)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 137 BBHs
- Dark sirens
- power-law plus peak mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog

### label_result_icarogw_PROD_dark_LCDM_MLTP_eps1.json (26d8867e45a1f1be0b6af67ea33b4c97)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 137 BBHs
- Dark sirens
- multipeak mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1.json (0a686a5136d121d4ed9b13be18e46612)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog

### label_result_icarogw_PROD_dark_LCDM_multipop_eps0.json (e8fe4a7c60764c6c48b7951b60ef5d25)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog using uniform luminosity weights ($\epsilon=0$)

### label_result_icarogw_PROD_dark_LCDM_multipop_empty.json (426793e257620c6dcafae2da8b9559d8)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog
- Assuming the galaxy catalog contains zero galaxies (validation check run)

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1.json (4624ab2f4f2d0697fed6af5a5e56246d)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1.json (17a61a87c764fec89e90b2846a8c491e)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1_narrow.json (f359c05dc14ec0c7e97ca7fdb8b91cf5)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model
- Putting a narrow prior on the Hubble constant [65,77]

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1_narrow.json (aa52f899710cce40fa1576f09902523b)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model
- Putting a narrow prior on the Hubble constant [65,77]

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1_spin.json (82dd668379ede5cd2af5d9e6b3289235)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog
- variant including spin modelling

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1_neffPE50.json (45f7304f60220158d447a3a1fb42ad28)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog
- Putting a cut on the effective number of PE equal to 50 (fiducial is 10)

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1_noneffPE.json (545bbca57529958d260f77e58a3f9807)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- Putting no cut on the effective number of PE

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1_neffINJ2000.json (a5209d250d2c660509550c0bed767096)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- redshift prior from the GLADE+ catalog
- Putting a cut on the effective number of injections equal to 2000 (fiducial is 4*$N_{GW}$)

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1_noneffINJ.json (a8a273327b67d29f69f56f6160050e24)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- Putting no cut on the effective number of injections

### label_result_icarogw_PROD_dark_LCDM_multipop_eps1_varlogL.json (c0ba2a68a7c4bc0149750ff79b8b613d)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- general relativity
- Putting a cut on the variance of the likelihood (<1) (stronger than applying cuts on the effective number of PE and injections)

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1_neffPE50.json (25488652adcd632c9c8f91f569b2e3fa)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model
- Putting a cut on the effective number of PE equal to 50

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1_noneffPE.json (97fc071c910f8e4c2ca209cb4b64db78)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model
- Putting no cut on the effective number of PE

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1_neffINJ2000.json (ec147f07ed1e2362f6edbf36f591b51b)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model
- Putting a cut on the effective number of injections equal to 2000

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1_noneffINJ.json (1219c19afeb1e474bcbb56681a730776)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model
- Putting no cut on the effective number of injections

### label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1_varlogL.json (f7d550f0c59de91c498f09d41607a85a)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: Xi0 model
- Putting a cut on the variance of the likelihood

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1_neffPE50.json (49235829e5314d87ffdb59b08e8a8827)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model
- Putting a cut on the effective number of PE equal to 50 (fiducial 10)

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1_noneffPE.json (d29a7f0ecc1881b0f8d29391809483ca)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model
- Putting no cut on the effective number of PE

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1_neffINJ2000.json (502dc78018f6d1c2b80076e799610d1a)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model
- Putting a cut on the effective number of injections equal to 2000 (fiducial 4*$N_{GW}$)

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1_noneffINJ.json (71133733f33150f7d1298ce28950f3e0)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model
- Putting no cut on the effective number of injections

### label_result_icarogw_PROD_dark_cMCDM_multipop_eps1_varlogL.json (a75da054585dd754fae715bdd285e0a6)

This file contains the posteriors of the hyper parameters, for the icarogw analysis:
- 141 CBCs
- Dark sirens
- FULLPOP-4.0 mass model
- flat Lambda-CDM cosmology
- Madau & Dickinson like merger rate model
- modified gravity: cM model
- Putting a cut on the variance of the likelihood (<1)

# Other standard sirens

### label_result_GW170817_H0_posterior.json (e0bc481e1fb362aed7c888e8f02ea0c1)

This file contains the H0 posterior obtained from GW170817. It replaces the H0_posterior.json file of the v1 (md5 c26930c30e69ea59616f51db89a256b2).