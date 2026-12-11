[![DOI](https://zenodo.org/badge/209026254.svg)](https://zenodo.org/badge/latestdoi/209026254)
# py_multislice

![](cbed.png)

Python multislice slice code

GPU accelerated using 
[pytorch](https://pytorch.org/)

Ionization based off [Flexible Atomic Code (FAC)](https://github.com/flexible-atomic-code/fac).

# Installation

1. Clone or branch this repo into a directory on your computer

```bash
    $ git clone https://github.com/HamishGBrown/py_multislice.git
```

2. (Optional) create a new conda environment for py_multislice:

```bash
    $ conda create --name py_multislice
    $ conda activate py_multislice
```

3. In the command-line (Linux or Mac) or your Python interpreter (Windows) install pytorch, you will need to choose the conda version appropriate for your GPU (or CPU only version if required) see [here](https://pytorch.org/get-started/locally/), and in the root directory of your local copy of the repo run the install command for py_multislice

```bash
    $ conda install pytorch torchvision torchaudio cudatoolkit=10.2 -c pytorch
    $ pip install -e .
```

   All necessary dependencies should also be installed, if you have issues try installing in a fresh anaconda environment (step 2).

4. For ionization based TEM simulations, the included `orb files` tables can supply
   bound wavefunctions and radial potentials without a PFAC installation. See the
   [orbital-file transition tutorial](Demos/Orbital_files.ipynb). Run from the
   repository root so the existing loader can find the tables. The loader falls
   back to FAC/PFAC for missing tables, or when `pref="pfac"` is requested.
   To use that path, install the flexible atomic code (FAC), including the Python
   interface (pfac), from [here](https://github.com/flexible-atomic-code/fac).

5. As an added precaution, run the Test.py script to ensure everything is working as expected

```bash
    $ python Test.py
```

    If you didn't instal PFAC in the last step then you will get error messages from the ionization routines, if you only want to perform non-ionization based TEM simulations then you can ignore these failed tests. You can also run run Orbital_normalization.py to test that the ionization cross-sections are being calculated appropriately.

# Documentation and demos

Documentation can be found [here](https://hamishgbrown.github.io/py_multislice/pyms/), for demonstrations and walk throughs on common simulation types see the Jupyter Notebooks in the [Demos](Demos/) folder. The Notebook for STEM-EELS is still under construction.

To calculate transition potentials from the bundled orbital tables, see the
[orbital-file transition tutorial](Demos/Orbital_files.ipynb).

To insert a substitutional dopant at a chosen specimen depth, see the
[single-dopant multislice tutorial](Demos/Single_dopant_multislice.ipynb).

For thermal diffuse scattering with an absorptive potential, see the
[absorptive multislice tutorial](Demos/Absorptive_multislice.ipynb).

For EELS and EDX maps from a STEM scan, see the
[effective scattering potential tutorial](Demos/STEM_EELS_EDX.ipynb).

To estimate dopant depth from a defocused EELS spectrum image, see the
[Bayesian inference tutorial](Demos/Bayesian_dopant_depth.ipynb).

To locate a dopant disk using a Poisson score map, see the
[EELS z-score tutorial](Demos/EELS_z_score.ipynb).

To compare multislice and scattering-matrix energy-filtered diffraction patterns,
see the [EFSTEM tutorial](Demos/EFSTEM.ipynb).

# Bug-fixes and contributions

Message me, leave a bug report and fork the repo. All contributions are welcome.

# Acknowledgements

A big thanks to [Philipp Pelz](https://github.com/PhilippPelz) for teaching me the ins and outs of pytorch and numerous other discussions on computing and electron microscopy. Credit to [Colin Ophus](https://github.com/cophus) for many discussions and much inspiration re the PRISM algorithm (of which he is the inventor). Thanks to my boss Jim Ciston for tolerating this side project! Thankyou to [Thomas Aarholt](https://github.com/thomasaarholt) for Python advice and testing of different libraries.  Thanks to Adrian D'Alfonso, Scott Findlay and Les Allen (my PhD advisor) for originally teaching me the art of multislice and ionization.


