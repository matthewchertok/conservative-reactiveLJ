# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

"""Single-rank checks of reactive forces and the shear virial."""

import hoomd
from hoomd import md
import numpy as np
import pytest


pytestmark = pytest.mark.serial


def _snapshot(positions):
    snap = hoomd.Snapshot()
    snap.configuration.box = [12, 12, 12, 0, 0, 0]
    snap.particles.N = len(positions)
    snap.particles.types = ["A"]
    snap.particles.position[:] = positions
    return snap


def _attach(sim, force, deformer=None):
    sim.operations.integrator = md.Integrator(
        dt=0.0005,
        methods=[md.methods.ConstantVolume(hoomd.filter.All())],
        forces=[force],
        deformer=deformer,
    )
    thermo = md.compute.ThermodynamicQuantities(hoomd.filter.All())
    sim.operations.computes.append(thermo)
    sim.always_compute_pressure = True
    sim.run(0)
    return thermo


def _trimer_energy(positions, model):
    # Only pairs 01 and 02 interact. Pair 01 lies between the LJ smoothing
    # window and the minimum. Pair 02 is in the coordination taper.
    r = np.linalg.norm(positions[1:] - positions[0], axis=1)
    u = 4 * (r**-12 - r**-6 - 1.5**-12 + 1.5**-6)
    # Each pair's excess coordination comes entirely from the other pair.
    raw = np.array([(1 + np.cos(np.pi * (r[1] - 1.3) / 0.2)) / 2, 1.0])
    weight = (1 + (raw + np.sqrt(raw**2 + 1e-12)) / 2) ** -4
    if model is md.many_body.ReactiveAH:
        depth = 1 + 4 * (1.5**-12 - 1.5**-6)
        return u[0] + (1 - weight[0]) * depth + weight[1] * u[1]
    return weight @ u


@pytest.mark.parametrize("model", [md.many_body.ReactiveLJ, md.many_body.ReactiveAH])
def test_reactive(simulation_factory, model):
    pos = np.array([[0.0, 0, 0], [1.055, 0.2, 0], [-0.22, 1.36, 0.1]])
    sim = simulation_factory(_snapshot(pos))
    force = model(md.nlist.Cell(buffer=0.3), "A", sigma=1, epsilon=1)
    thermo = _attach(sim, force)
    gpu = isinstance(sim.device, hoomd.device.GPU)
    assert type(force._cpp_obj).__name__ == model.__name__ + (
        "ForceComputeGPU" if gpu else "ForceCompute"
    )

    def derivative(direction):
        h = 1e-5
        plus = _trimer_energy(pos + h * direction, model)
        minus = _trimer_energy(pos - h * direction, model)
        return (plus - minus) / (2 * h)

    numerical = np.empty_like(pos)
    for index in np.ndindex(pos.shape):
        direction = np.zeros_like(pos)
        direction[index] = 1
        numerical[index] = -derivative(direction)
    shear = np.zeros_like(pos)
    shear[:, 0] = pos[:, 1]
    xy = -derivative(shear)
    assert force.energy == pytest.approx(_trimer_energy(pos, model), abs=2e-5)
    np.testing.assert_allclose(force.forces, numerical, atol=2e-4)
    np.testing.assert_allclose(force.forces.sum(axis=0), 0, atol=2e-5)
    assert force.virials[:, 1].sum() == pytest.approx(xy, abs=2e-4)
    assert thermo.pressure_tensor[1] * sim.state.box.volume == pytest.approx(xy, abs=2e-4)

    # Scalar updates must reach the native force and failed updates must roll back.
    force.epsilon = 2
    with pytest.raises(ValueError):
        force.weakening_inner = 1.6
    assert force.weakening_inner is None
    assert force._cpp_obj.get_params()["epsilon"] == 2
    with pytest.raises(RuntimeError):
        force.reactive_type = "B"
    sim.run(1)
    new_snap = sim.state.get_snapshot()
    expected = 2 * _trimer_energy(new_snap.particles.position, model)
    assert force.energy == pytest.approx(expected, abs=2e-5)
    sim.operations.integrator.forces.clear()
    assert not force.nlist._attached


@pytest.mark.parametrize("kT", [0.0, 1.0])
def test_dpd_shear_virial(simulation_factory, kT):
    # At A=0 the entire virial comes from the thermostat. With no y velocity
    # there is also no kinetic contribution to the xy pressure.
    snap = _snapshot([[0.3, 0.4, 0], [-0.3, -0.4, 0]])
    snap.particles.velocity[:, 0] = [0.5, -0.5]
    sim = simulation_factory(snap)
    dpd = md.pair.DPD(nlist=md.nlist.Cell(buffer=0.3), kT=kT, default_r_cut=1.5)
    dpd.params["A", "A"] = dict(A=0.0, gamma=4.5)
    thermo = _attach(sim, dpd)
    xy = 0.6 * dpd.forces[0, 1]
    if kT == 0:
        assert xy == pytest.approx(-4.5 * (1 - 1 / 1.5) ** 2 * 0.6**2 * 0.8, rel=1e-5)
    else:
        assert abs(xy) > 1e-5
    assert dpd.virials[:, 1].sum() == pytest.approx(xy, rel=1e-5)
    assert thermo.pressure_tensor[1] * sim.state.box.volume == pytest.approx(xy, rel=1e-5)


def test_dpd_moving_image(simulation_factory):
    # The particles start at rest on opposite sides of y. Only the motion of
    # the periodic image drives dissipation at the first force evaluation.
    sim = simulation_factory(_snapshot([[0.3, 5.6, 0], [-0.3, -5.6, 0]]))
    dpd = md.pair.DPD(nlist=md.nlist.Cell(buffer=0.3), kT=0.0, default_r_cut=1.5)
    dpd.params["A", "A"] = dict(A=0.0, gamma=4.5)
    rate = 0.1
    deformer = md.deform.LeesEdwardsBoxDeformer(shear_rate=rate)
    thermo = _attach(sim, dpd, deformer)
    sim.run(1)
    box = sim.state.box
    dr = np.array([0.6 - box.Ly * box.xy, -0.8, 0])
    dv = np.array([-box.Ly * rate, 0, 0])
    r = np.linalg.norm(dr)
    f = -4.5 * (1 - r / 1.5) ** 2 * (dv @ dr) * dr / r**2
    snap = sim.state.get_snapshot()
    velocity = snap.particles.velocity
    kinetic = velocity[:, 0] @ velocity[:, 1]
    stress = thermo.pressure_tensor[1] * box.volume - kinetic
    assert stress == pytest.approx(dr[0] * f[1], rel=2e-5)
