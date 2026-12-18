## HOOMD-blue with ReactiveLJ and ReactiveAH

This fork provides two conservative coordination-dependent forces in
`hoomd.md.many_body`. Both run on a single CPU rank or a single NVIDIA GPU.
ReactiveLJ weakens the attractive part of the shifted Lennard-Jones potential
with optional Hermite smoothing. ReactiveAH joins the two branches at the
Lennard-Jones minimum. Both forces include the derivatives of the coordination
weight in forces and virials.

```python
import hoomd

force = hoomd.md.many_body.ReactiveAH(
    nlist=hoomd.md.nlist.Cell(buffer=0.3),
    reactive_type="sticky",
    sigma=1.0,
    epsilon=3.0,
)
```

Use `ReactiveLJ` in the same example for the other model. Choose the particle
type and neighbor-list exclusions to match the simulation. Both classes default
to a cutoff of 1.5 sigma, a coordination taper from 1.3 to 1.5 sigma, and an
exponent of 4.

This integration uses [HOOMD-blue 18325241b](https://github.com/glotzerlab/hoomd-blue/commit/18325241b1fa7caa13797b8d441afb4e48d3f6c4)
after the 7.2.2 release, including [the DPD virial update](https://github.com/glotzerlab/hoomd-blue/pull/2400).
ReactiveAH was ported from the [Webb group's matched melt comparison](https://github.com/webbtheosim/reactiveLJ/tree/44bd0e7a666a13209986211253f37e327a0c665b/simulation_package/melt/reactive_ah_comparison_20261029)
([license](LICENSE-ReactiveAH)). The extension is integrated into the MD module.

Follow the [build instructions](BUILDING.rst) with MD enabled. From the build
directory, run `python -m pytest hoomd/md/pytest/test_reactive.py`. The tests
cover both reactive forces, shear virials, and DPD interactions across a moving
Lees-Edwards boundary.

[![HOOMD-blue](sphinx-doc/hoomdblue-logo-horizontal.svg)](https://glotzerlab.engin.umich.edu/hoomd-blue/)

[![Citing HOOMD](https://img.shields.io/badge/cite-hoomd-blue.svg)](https://hoomd-blue.readthedocs.io/en/latest/citing.html)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/hoomd.svg?style=flat)](https://anaconda.org/conda-forge/hoomd)
[![conda-forge Downloads](https://img.shields.io/conda/dn/conda-forge/hoomd.svg?style=flat)](https://anaconda.org/conda-forge/hoomd)
[![Read the Docs](https://img.shields.io/readthedocs/hoomd-blue/latest.svg)](https://hoomd-blue.readthedocs.io/en/latest/?badge=latest)
[![Contributors](https://img.shields.io/github/contributors-anon/glotzerlab/hoomd-blue.svg?style=flat)](https://hoomd-blue.readthedocs.io/en/latest/credits.html)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-green.svg)](LICENSE)

**HOOMD-blue** is a Python package that runs simulations of particle systems on CPUs and GPUs. It
performs hard particle Monte Carlo simulations of a variety of shape classes and molecular dynamics
simulations of particles with a range of pair, bond, angle, and other potentials. Many features are
targeted at the soft matter research community, though the code is general and capable of many
types of particle simulations.

## Resources

- [Documentation](https://hoomd-blue.readthedocs.io/):
  Tutorial, full Python API description, and usage information.
- [Citing HOOMD-blue](https://hoomd-blue.readthedocs.io/en/latest/citing.html)
  How to cite the code.
- [Installation guide](INSTALLING.rst):
  Instructions for installing **HOOMD-blue** binaries.
- [Compilation guide](BUILDING.rst):
  Instructions for compiling **HOOMD-blue**.
- [HOOMD-blue discussion board](https://github.com/glotzerlab/hoomd-blue/discussions/):
  Ask the **HOOMD-blue** user community for help.
- [HOOMD-blue website](https://glotzerlab.engin.umich.edu/hoomd-blue/):
  Additional information and publications.
- [HOOMD-blue benchmark scripts](https://github.com/glotzerlab/hoomd-benchmarks):
  Scripts to evaluate the performance of HOOMD-blue simulations.
- [HOOMD-blue validation tests](https://github.com/glotzerlab/hoomd-validation):
  Scripts to validate that HOOMD-blue performs accurate simulations.

## Related tools

- [hoomd-rs](https://hoomd-rs.readthedocs.io/):
  Infinitely customizable MC/MD simulations and order parameter computations in Rust.
  **Faster** than HOOMD-blue in most benchmarks.
- [freud](https://freud.readthedocs.io/):
  Analyze HOOMD-blue simulation results with the **freud** Python library.
- [signac](https://signac.readthedocs.io/):
  Manage your workflow with **signac**.
- [Molecular Simulation Design Framework (MoSDeF)] tools:

  - [`mbuild`]: Assemble reusable components into complex molecular systems.
  - [`foyer`]: Perform atom-typing and define classical molecular modeling force fields.
  - [`gmso`]: A flexible and mutable data structure for chemical topologies that writes HOOMD-blue formats.

[Molecular Simulation Design Framework (MoSDeF)]: https://mosdef.org/
[`mbuild`]: https://mbuild.mosdef.org/
[`foyer`]: https://foyer.mosdef.org/
[`gmso`]: https://gmso.mosdef.org/

## Example scripts

These examples demonstrate some of the Python API.

Hard particle Monte Carlo:
```python
import hoomd

mc = hoomd.hpmc.integrate.ConvexPolyhedron()
mc.shape['octahedron'] = dict(vertices=[
    (-0.5, 0, 0),
    (0.5, 0, 0),
    (0, -0.5, 0),
    (0, 0.5, 0),
    (0, 0, -0.5),
    (0, 0, 0.5),
])

cpu = hoomd.device.CPU()
sim = hoomd.Simulation(device=cpu, seed=20)
sim.operations.integrator = mc
# The tutorial describes how to construct an initial configuration 'init.gsd'.
sim.create_state_from_gsd(filename='init.gsd')

sim.run(1e5)
```

Molecular dynamics:
```python
import hoomd

cell = hoomd.md.nlist.Cell(buffer=0.4)
lj = hoomd.md.pair.LJ(nlist=cell)
lj.params[('A', 'A')] = dict(epsilon=1, sigma=1)
lj.r_cut[('A', 'A')] = 2.5

integrator = hoomd.md.Integrator(dt=0.005)
integrator.forces.append(lj)
bussi = hoomd.md.methods.thermostats.Bussi(kT=1.5)
nvt = hoomd.md.methods.ConstantVolume(filter=hoomd.filter.All(), thermostat=bussi)
integrator.methods.append(nvt)

gpu = hoomd.device.GPU()
sim = hoomd.Simulation(device=gpu)
sim.operations.integrator = integrator
# The tutorial describes how to construct an initial configuration 'init.gsd'.
sim.create_state_from_gsd(filename='init.gsd')
sim.state.thermalize_particle_momenta(filter=hoomd.filter.All(), kT=1.5)

sim.run(1e5)
```

## Change log

[CHANGELOG.rst](CHANGELOG.rst) contains the full change log.

## Contributing to HOOMD-blue

Contributions are welcomed via [pull requests](https://github.com/glotzerlab/hoomd-blue/pulls).
Please report bugs and suggest feature enhancements via the [issue
tracker](https://github.com/glotzerlab/hoomd-blue/issues). See [CONTRIBUTING.rst](CONTRIBUTING.rst)
and [ARCHITECTURE.md](ARCHITECTURE.md) for more information.

## License

**HOOMD-blue** is available under the [3-clause BSD license](LICENSE).
