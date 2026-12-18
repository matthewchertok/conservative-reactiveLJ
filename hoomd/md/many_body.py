# Copyright (c) 2009-2026 The Regents of the University of Michigan.
# Part of HOOMD-blue, released under the BSD 3-Clause License.

r"""Triplet force classes apply a force and virial on every particle in the
simulation state commensurate with the potential energy:

.. math::

    U_\mathrm{many-body} = \frac{1}{2} \sum_{i=0}^{N_\mathrm{particles}-1}
                           \sum_{j \ne i}
                           \sum_{j \ne k} U(\vec{r}_{ij}, \vec{r}_{ik})

where :math:`\vec{r}_{ij} = \mathrm{minimum\_image}(\vec{r}_j - \vec{r}_i)`.
`Triplet` applies a short range cutoff for performance and assumes that both
:math:`U(\vec{r}_{ij}, \vec{r}_{ik})` and its derivatives are 0 when
:math:`r_{ij} > r_\mathrm{cut}` or :math:`r_{ik} > r_\mathrm{cut}`.

Specifically, the force :math:`\vec{F}` applied to each particle :math:`i` is:

.. math::
    \vec{F_i} =
    \begin{cases}
     -\nabla V(\vec r_{ij}, \vec r_{ik})
            & r_{ij} < r_{\mathrm{cut}}
            \land r_{ik} < r_{\mathrm{cut}} \\
        0 & \mathrm{otherwise}
    \end{cases}

The per particle energy terms are:

.. math::

    U_i = \frac{1}{2} \sum_{j \ne i}
          \sum_{j \ne k} U(\vec{r}_{ij}, \vec{r}_{ik})
          [r_{ij} < r_{\mathrm{cut}} \land r_{ik} < r_{\mathrm{cut}}]
"""

import copy
import warnings

import hoomd
from hoomd.data.parameterdicts import ParameterDict, TypeParameterDict
from hoomd.data.typeconverter import positive_real, nonnegative_real, OnlyIf
from hoomd.data.typeparam import TypeParameter
from hoomd.md import _md
from hoomd.md.force import Force
import inspect


class Triplet(Force):
    """Base class triplet force.

    `Triplet` is the base class for many-body triplet forces.

    Warning:
        This class should not be instantiated by users. The class can be used
        for `isinstance` or `issubclass` checks.

    Warning:
        Currently HOOMD-blue does not support reverse force communication
        between MPI domains on the GPU. Since reverse force communication is
        required for the calculation of three-body forces, attempting to use
        this potential on the GPU with MPI will result in an error.

    {inherited}

    **Members defined in** `Triplet`:

    .. py:attribute:: r_cut

        *r_cut* :math:`[\\mathrm{length}]`, Cuttoff radius beyond which the energy and
            force are 0.

        Type: `TypeParameter` [`tuple` [``particle_type``, ``particle_type``],
        `float`])

    .. py:attribute:: nlist

        Neighbor list used to compute the triplet potential.

        Type: `hoomd.md.nlist.NeighborList`
    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Force._doc_inherited)
    )
    _doc_inherited = (
        Force._doc_inherited
        + """

    **Members inherited from**
    `Triplet <hoomd.md.many_body.Triplet>`:

    .. py:attribute:: r_cut

        Cuttoff radius beyond which the energy and force are 0.
        `Read more... <hoomd.md.many_body.Triplet.r_cut>`

    .. py:attribute:: nlist

        Neighbor list used to compute the triplet potential.
        `Read more... <hoomd.md.many_body.Triplet.nlist>`
    """
    )

    def __init__(self, nlist, default_r_cut=None):
        super().__init__()
        r_cut_param = TypeParameter(
            "r_cut", "particle_types", TypeParameterDict(positive_real, len_keys=2)
        )
        if default_r_cut is not None:
            r_cut_param.default = default_r_cut
        self._add_typeparam(r_cut_param)
        self._param_dict.update(ParameterDict(nlist=hoomd.md.nlist.NeighborList))
        self.nlist = nlist

    def _setattr_param(self, attr, value):
        if attr == "nlist":
            self._nlist_setter(value)
            return
        super()._setattr_param(attr, value)

    def _nlist_setter(self, new_nlist):
        if self._attached:
            raise RuntimeError("nlist cannot be set after scheduling.")
        self._param_dict._dict["nlist"] = new_nlist

    def _attach_hook(self):
        if self.nlist._attached and self.nlist._simulation != self._simulation:
            warnings.warn(
                f"{self} object is creating a new equivalent neighbor list."
                f" This is happending since the force is moving to a new "
                f"simulation. Explicitly set the nlist to hide this warning.",
                RuntimeWarning,
            )
            self.nlist = copy.deepcopy(self.nlist)
        self.nlist._attach(self._simulation)
        self.nlist._cpp_obj.setStorageMode(_md.NeighborList.storageMode.full)
        if isinstance(self._simulation.device, hoomd.device.CPU):
            cls = getattr(_md, self._cpp_class_name)
        else:
            cls = getattr(_md, self._cpp_class_name + "GPU")

        self._cpp_obj = cls(self._simulation.state._cpp_sys_def, self.nlist._cpp_obj)


class Tersoff(Triplet):
    r"""Tersoff force.

    Args:
        nlist (hoomd.md.nlist.NeighborList): Neighbor list
        default_r_cut (float): Default cutoff radius :math:`[\mathrm{length}]`.

    The Tersoff potential is a bond-order potential based on the Morse potential
    that accounts for the weakening of individual bonds with increasing
    coordination number. It does this by computing a modifier to the attractive
    term of the potential. The modifier contains the effects of third-bodies on
    the bond energies. The potential also includes a smoothing function around
    the cutoff. The implemented smoothing function is exponential in nature as
    opposed to the sinusoid used by `J. Tersoff 1988`_.

    .. _J. Tersoff 1988:
      https://journals.aps.org/prb/abstract/10.1103/PhysRevB.38.9902

    `Tersoff` computes the Tersoff three-body force on every particle in the
    simulation state. Despite the fact that the Tersoff potential accounts for
    the effects of third bodies, the species of the third body is irrelevant. It
    can thus use type-pair parameters similar to those of the pair potentials:

    .. math::

        U_{ij}(r) = \frac{1}{2} f_C(r_{ij})
            \left[f_R(r_{ij}) + b_{ij}f_A(r_{ij})\right]

    where

    .. math::

        f_R(r) = A_1e^{\lambda_1(r_D-r)}

        f_A(r) = A_2e^{\lambda_2(r_D-r)}

    .. math::
        f_C(r) =
        \begin{cases}
            1 & r < r_{\mathrm{cut}} - r_{CT} \\
            \exp \left[-\alpha\frac{x(r)^3}{x(r)^3 - 1} \right]
                & r_{\mathrm{cut}} - r_{CT} < r < r_{\mathrm{cut}} \\
            0 & r > r_{\mathrm{cut}}
        \end{cases}

    .. math::

        b_{ij} = (1 + \gamma^n\chi_{ij}^n)^{\frac{-1}{2n}}

    In the definition of :math:`f_C(r)`, there is a quantity :math:`x(r)`, which
    is defined as

    .. math::

        x(r) = \frac{r - (r_{\mathrm{cut}} - r_{CT})}{r_{CT}}

    which ensures continuity between the different regions of the potential. In
    the definition of :math:`b_{ij}`, there is a quantity :math:`\chi_{ij}`
    which is defined as

    .. math::

        \chi_{ij} = \sum_{k \neq i,j} f_C(r_{ik})
                     \cdot e^{\lambda_3^3 |r_{ij} - r_{ik}|^3}
        \cdot g(\theta_{ijk})

        g(\theta_{ijk}) = 1 + \frac{c^2}{d^2}
                           - \frac{c^2}{d^2 + |m - \cos(\theta_{ijk})|^2}


    Example::

        nl = md.nlist.Cell()
        tersoff = md.many_body.Tersoff(default_r_cut=1.3, nlist=nl)
        tersoff.params[('A', 'B')] = dict(magnitudes=(2.0, 1.0), lambda3=5.0)

    {inherited}


    **Members defined in** `Tersoff`:

    .. py:attribute:: params

        The Tersoff potential parameters. The dictionary has the following
        keys:

        * ``magnitudes`` (tuple[`float`, `float`]) - :math:`(A_1, A_2)` -
          Magnitudes of the repulsive and attractive
          terms (*default*: (1.0, 1.0)) :math:`[\mathrm{energy}]`
        * ``exp_factors`` (tuple[`float`, `float`]) -
          :math:`(\lambda_1, \lambda_2)` - exponential factors of the
          repulsive and attractive
          terms (*default*: 2.0) :math:`[\mathrm{length}^{-1}]`
        * ``lambda3`` (`float`) - :math:`\lambda_3` - exponential factor in
          :math:`\chi_{ij}` (*default*: 0.0) :math:`[\mathrm{length}^{-1}]`
        * ``dimer_r`` (`float`) - :math:`r_D` - length shift in attractive
          and repulsive terms (*default*: 1.5) :math:`[\mathrm{length}]`
        * ``cutoff_thickness`` (`float`) - :math:`r_{CT}` - distance which
          defines the different regions of the
          potential (*default*: 0.2) :math:`[\mathrm{length}]`
        * ``alpha`` (`float`) - :math:`\alpha` - decay rate of the cutoff
          term
          :math:`f_C(r)` (*default*: 3.0) :math:`[\mathrm{dimensionless}]`
        * ``n`` (`float`) - :math:`n` - power in
          :math:`b_{ij}` (*default*: 0.0) :math:`[\mathrm{dimensionless}]`
        * ``gamma`` (`float`) - :math:`\gamma` - coefficient in
          :math:`b_{ij}` (*default*: 0.0) :math:`[\mathrm{dimensionless}]`
        * ``c`` (`float`) - :math:`c` - coefficient in
          :math:`g(\theta)` (*default*: 0.0) :math:`[\mathrm{dimensionless}]`
        * ``d`` (`float`) - :math:`d` - coefficient in
          :math:`g(\theta)` (*default*: 1.0) :math:`[\mathrm{dimensionless}]`
        * ``m`` (`float`) - :math:`m` - coefficient in
          :math:`g(\theta)` (*default*: 0.0) :math:`[\mathrm{dimensionless}]`

        Type: `TypeParameter` [`tuple` [``particle_type``, ``particle_type``],
        `dict`]
    """

    _cpp_class_name = "PotentialTersoff"
    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Triplet._doc_inherited)
    )

    def __init__(self, nlist, default_r_cut=None):
        super().__init__(nlist, default_r_cut)
        params = TypeParameter(
            "params",
            "particle_types",
            TypeParameterDict(
                cutoff_thickness=0.2,
                magnitudes=(1.0, 1.0),
                exp_factors=(2.0, 1.0),
                lambda3=0.0,
                dimer_r=1.5,
                n=0.0,
                gamma=0.0,
                c=0.0,
                d=1.0,
                m=0.0,
                alpha=3.0,
                len_keys=2,
            ),
        )
        self._add_typeparam(params)


class RevCross(Triplet):
    r"""Reversible crosslinker three-body force.

    Args:
        nlist (hoomd.md.nlist.NeighborList): Neighbor list
        default_r_cut (float): Default cutoff radius :math:`[\mathrm{length}]`.

    `RevCross` computes the revcross three-body force on every particle in the
    simulation state. Despite the fact that the revcross potential accounts for
    the effects of third bodies, it is actually just a combination of two body
    potential terms. It can thus use type-pair parameters similar to those of
    the pair potentials.

    The RevCross potential has been described in detail in
    `S. Ciarella and W.G. Ellenbroek 2019 <https://arxiv.org/abs/1912.08569>`_.
    It is based on a generalized Lennard-Jones pairwise attraction to form bonds
    between interacting particles:

    .. math::
        U_{ij}(r) =
        \begin{cases}
        4 \varepsilon \left[
            \left( \dfrac{ \sigma}{r_{ij}} \right)^{2n}
            - \left( \dfrac{ \sigma}{r_{ij}} \right)^{n}
        \right] & r < r_\mathrm{cut} \\
        0 & r \ge r_\mathrm{cut}
        \end{cases}

    Then an additional three-body repulsion is evaluated to compensate the bond
    energies imposing single bond per particle condition:

    .. math::

        v^{\left( 3b \right)}_{ijk} = \lambda_3 \epsilon
        \hat{v}^{ \left( 2b \right)}_{ij}
        \left(\vec{r}_{ij}\right)
        \cdot \hat{v}^{ \left( 2b \right)}_{ik}
        \left(\vec{r}_{ik}\right)~,

    where the two body potential is rewritten as:

    .. math::

        \hat{v}^{ \left( 2b \right)}_{ij}\left(\vec{r}_{ij}\right) =
        \begin{cases}
        1 & r \le r_{min} \\
        - \dfrac{v_{ij}\left(\vec{r}_{ij}\right)}{\epsilon}
            & r > r_{min} \\
        \end{cases}

    .. attention::

        The RevCross potential models an asymmetric interaction between two
        different chemical moieties that can form a reversible bond. This
        requires the definition of (at least) two different types of particles.
        A reversible bond is only possible between two different species,
        otherwise :math:`v^{\left( 3b \right)}_{ijk}`, would prevent any bond.
        In our example we then set the interactions for types A and B with
        ``rev_c.params[[('A','B'),('A','B')]]`` to
        ``{"sigma": 0.0, "n": 0, "epsilon": 0, "lambda3": 0}``
        and the only non-zero energy only between the different types with
        setting ``rev_c.params[('A','B')]`` to
        ``{"sigma":1, "n": 100, "epsilon": 100, "lambda3": 1}``.
        Notice that the number of the minority species corresponds to the
        maximum number of bonds.


    This three-body term also tunes the energy required for a bond swap through
    the unitless coefficient :math:`\lambda_3` .
    In `S. Ciarella and W.G. Ellenbroek 2019
    <https://arxiv.org/abs/1912.08569>`__
    is explained that setting :math:`\lambda_3=1` corresponds to no energy
    requirement to initiate bond swap, while this energy barrier scales roughly
    as :math:`\beta \Delta E_\text{sw} =\beta \varepsilon(\lambda_3-1)`.

    Note:
        Choosing :math:`\lambda<1` pushes the system to cluster because the
        three-body term is not enough to compensate the energy of multiple
        bonds, so it may cause nonphysical situations.

    Example::

        nl = md.nlist.Cell()
        bond_swap = md.many_body.RevCross(default_r_cut=1.3,nlist=nl)
        bond_swap.params[('A', 'A'), ('B', 'B')] = {
            "sigma":0,"n": 0, "epsilon": 0, "lambda3": 0}
        # a bond can be made only between A-B and not A-A or B-B
        bond_swap.params[('A','B')] = {
            "sigma": 1, "n": 100, "epsilon": 10, "lambda3": 1}

    {inherited}


    **Members defined in** `RevCross`:

    .. py:attribute:: params

        The revcross potential parameters. The dictionary has the following
        keys:

        * ``epsilon`` (`float`, **required**) - :math:`\varepsilon`
          :math:`[\mathrm{energy}]`

        * ``sigma`` (`float`, **required**) - :math:`\sigma`
          :math:`[\mathrm{length}]`

        * ``n`` (`float`, **required**) - :math:`n`
          :math:`[\mathrm{dimensionless}]`

        * ``lambda3`` (`float`, **required**) - :math:`\lambda_3`
          :math:`[\mathrm{dimensionless}]`

        Type: `TypeParameter` [`tuple` [``particle_type``, ``particle_type``],
        `dict`]
    """

    _cpp_class_name = "PotentialRevCross"
    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Triplet._doc_inherited)
    )

    def __init__(self, nlist, default_r_cut=None):
        super().__init__(nlist, default_r_cut)
        params = TypeParameter(
            "params",
            "particle_types",
            TypeParameterDict(sigma=2.0, n=1.0, epsilon=1.0, lambda3=1.0, len_keys=2),
        )
        self._add_typeparam(params)


class SquareDensity(Triplet):
    r"""Soft force for simulating a van der Waals liquid.

    Args:
        nlist (hoomd.md.nlist.NeighborList): Neighbor list
        default_r_cut (float): Default cutoff radius :math:`[\mathrm{length}]`.

    `SquareDensity` that the square density three-body force should on every
    particle in the simulation state.

    The self energy per particle takes the form:

    .. math::

        \Psi^{ex} = B (\rho - A)^2

    which gives a pair-wise additive, three-body force:

    .. math::

        \vec{f}_{ij} = \left( B (n_i - A) + B (n_j - A) \right) w'_{ij}
        \vec{e}_{ij}

    Here, :math:`w_{ij}` is a quadratic, normalized weighting function,

    .. math::

        w(x) = \frac{15}{2 \pi r_{c,\mathrm{weight}}^3}
               (1-r/r_{c,\mathrm{weight}})^2

    The local density at the location of particle *i* is defined as

    .. math::

        n_i = \sum\limits_{j\neq i} w_{ij}
              \left(\big| \vec r_i - \vec r_j \big|\right)

    Example::

        nl = nlist.Cell()
        sqd = md.many_body.SquareDensity(nl, default_r_cut=3.0)
        sqd.params[("A", "B")] = dict(A=1.0, B=2.0)
        sqd.params[("B", "B")] = dict(A=2.0, B=2.0, default_r_on=1.0)

    For further details regarding this multibody potential, see

    [1] P. B. Warren, "Vapor-liquid coexistence in many-body dissipative
    particle dynamics" Phys. Rev. E. Stat. Nonlin. Soft Matter Phys., vol. 68,
    no. 6 Pt 2, p. 066702, 2003.

    {inherited}

    **Members defined in** `SquareDensity`:

    .. py:attribute:: params

        The SquareDensity potential parameters. The dictionary has the
        following keys:

        * ``A`` (`float`, **required**) - :math:`A` - mean density
          (*default*:0) :math:`[\mathrm{length}^{-2}]` in 2D and
          :math:`[\mathrm{length}^{-3}]` in 3D
        * ``B`` (`float`, **required**) - :math:`B` - coefficient of the
          harmonic density term
          :math:`[\mathrm{energy} \cdot \mathrm{length}^4]` in 2D and
          :math:`[\mathrm{energy} \cdot \mathrm{length}^6]` in 3D

        Type: `TypeParameter` [`tuple` [``particle_type``, ``particle_type``],
        `dict`]
    """

    _cpp_class_name = "PotentialSquareDensity"
    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Triplet._doc_inherited)
    )

    def __init__(self, nlist, default_r_cut=None):
        super().__init__(nlist, default_r_cut)
        params = TypeParameter(
            "params", "particle_types", TypeParameterDict(A=0.0, B=float, len_keys=2)
        )
        self._add_typeparam(params)


class LiuOConnorTersoff(Force):
    r"""Optimized Liu/O'Connor isotropic Tersoff force.

    `LiuOConnorTersoff` implements the restricted Tersoff form used for the
    associative sticker comparison in Liu and O'Connor. It assumes one sticky
    particle type, :math:`g(\theta)=1`, and no distance-mismatch term
    (:math:`\lambda_3=0`), so the bond-order coordination is just
    :math:`\chi_{ij}=\sum_{k \ne i,j} f_C(r_{ik})`.

    This class is intended for side-by-side timing comparisons with
    `Tersoff`, not as a general replacement for `Tersoff`.

    Attributes:
        nlist (hoomd.md.nlist.NeighborList): Neighbor list used to construct the
            interaction.
        sticky_type (str): Particle type that participates in the sticky
            interaction.
        A1 (float): Repulsive magnitude.
        A2 (float): Attractive magnitude.
        lambda1 (float): Repulsive exponential factor.
        lambda2 (float): Attractive exponential factor.
        dimer_r (float): Dimer reference separation.
        cutoff_thickness (float): Thickness of the exponential cutoff shell.
        r_cut (float): Cutoff distance.
        alpha (float): Cutoff smoothing parameter using the same sign convention
            as `Tersoff`.
        n (float): Bond-order exponent.
        gamma (float): Bond-order prefactor.
    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Force._doc_inherited)
    )

    def __init__(
        self,
        nlist,
        sticky_type,
        A1,
        A2,
        lambda1,
        lambda2,
        dimer_r,
        cutoff_thickness,
        r_cut,
        alpha,
        n,
        gamma,
    ):
        super().__init__()

        param_dict = ParameterDict(
            nlist=hoomd.md.nlist.NeighborList,
            sticky_type=str,
            A1=nonnegative_real,
            A2=nonnegative_real,
            lambda1=float,
            lambda2=float,
            dimer_r=positive_real,
            cutoff_thickness=positive_real,
            r_cut=positive_real,
            alpha=float,
            n=positive_real,
            gamma=nonnegative_real,
        )

        param_dict["nlist"] = nlist
        param_dict["sticky_type"] = sticky_type
        param_dict["A1"] = A1
        param_dict["A2"] = A2
        param_dict["lambda1"] = lambda1
        param_dict["lambda2"] = lambda2
        param_dict["dimer_r"] = dimer_r
        param_dict["cutoff_thickness"] = cutoff_thickness
        param_dict["r_cut"] = r_cut
        param_dict["alpha"] = alpha
        param_dict["n"] = n
        param_dict["gamma"] = gamma

        self._param_dict.update(param_dict)

    def _effective_parameters(self):
        if self.cutoff_thickness >= self.r_cut:
            raise ValueError("cutoff_thickness must be less than r_cut")

        return (
            self.A1,
            self.A2,
            self.lambda1,
            self.lambda2,
            self.dimer_r,
            self.cutoff_thickness,
            self.r_cut,
            self.alpha,
            self.n,
            self.gamma,
        )

    def _apply_cpp_parameters(self):
        if not self._attached:
            return

        self._cpp_obj.setParameters(*self._effective_parameters())

    def _setattr_param(self, attr, value):
        if attr == "nlist":
            if self._attached:
                raise RuntimeError("nlist cannot be set after scheduling.")
            self._param_dict._dict["nlist"] = value
            return
        if attr == "sticky_type" and self._attached:
            raise RuntimeError("sticky_type cannot be set after scheduling.")

        super()._setattr_param(attr, value)

        if attr not in ("nlist", "sticky_type"):
            self._apply_cpp_parameters()

    def _attach_hook(self):
        if self.nlist._attached and self.nlist._simulation != self._simulation:
            warnings.warn(
                f"{self} object is creating a new equivalent neighbor list."
                f" This is happending since the force is moving to a new "
                f"simulation. Explicitly set the nlist to hide this warning.",
                RuntimeWarning,
            )
            self.nlist = copy.deepcopy(self.nlist)

        self.nlist._attach(self._simulation)

        if isinstance(self._simulation.device, hoomd.device.CPU):
            cpp_cls = _md.LiuOConnorTersoffForceCompute
        else:
            cpp_cls = _md.LiuOConnorTersoffForceComputeGPU

        self._cpp_obj = cpp_cls(
            self._simulation.state._cpp_sys_def,
            self.nlist._cpp_obj,
            self.sticky_type,
            *self._effective_parameters(),
        )


class ReactiveLJ(Force):
    r"""Coordination-attenuated Lennard-Jones force.

    `ReactiveLJ` modulates the attractive branch of the Lennard-Jones
    interaction according to each particle's local coordination. Attractive
    interactions weaken as additional reactive neighbors approach either member
    of the pair, enabling dynamic bond swapping.

    Attributes:
        nlist (hoomd.md.nlist.NeighborList): Neighbor list used to construct the
            interaction.
        reactive_type (str): Name of the particle type that participates in the
            reactive interaction.
        sigma (float): Lennard-Jones :math:`\sigma` :math:`[\mathrm{length}]`.
        epsilon (float): Lennard-Jones :math:`\epsilon` :math:`[\mathrm{energy}]`.
        r_cut (float | None): Cutoff distance. When ``None`` defaults to
            ``1.5 * sigma``.
        weakening_inner (float | None): Inner radius of the coordination window.
            When ``None`` defaults to ``1.3 * sigma``.
        weakening_outer (float | None): Outer radius of the coordination window.
            When ``None`` defaults to ``1.5 * sigma``.
        weakening_exponent (float): Attenuation exponent (non-negative).
        smooth_elbow (bool): Enables Hermite smoothing around the Lennard-Jones
            elbow.
        smooth_kappa (float): Prefactor that sets the smoothing window
            half-width (default ``0.05``).
        smooth_beta (float): Exponent controlling how the smoothing window
            closes as weakening increases (default ``1``).
    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Force._doc_inherited)
    )

    _cpp_class_name = "ReactiveLJForceCompute"

    def __init__(
        self,
        nlist,
        reactive_type,
        sigma,
        epsilon,
        r_cut=None,
        weakening_inner=None,
        weakening_outer=None,
        weakening_exponent=4.0,
        smooth_elbow=True,
        smooth_kappa=0.05,
        smooth_beta=1.0,
    ):
        super().__init__()

        optional_positive = OnlyIf(positive_real, allow_none=True)

        param_dict = ParameterDict(
            nlist=hoomd.md.nlist.NeighborList,
            reactive_type=str,
            sigma=positive_real,
            epsilon=positive_real,
            r_cut=optional_positive,
            weakening_inner=optional_positive,
            weakening_outer=optional_positive,
            weakening_exponent=nonnegative_real,
            smooth_elbow=bool,
            smooth_kappa=nonnegative_real,
            smooth_beta=positive_real,
        )

        param_dict["nlist"] = nlist
        param_dict["reactive_type"] = reactive_type
        param_dict["sigma"] = sigma
        param_dict["epsilon"] = epsilon
        param_dict["r_cut"] = r_cut
        param_dict["weakening_inner"] = weakening_inner
        param_dict["weakening_outer"] = weakening_outer
        param_dict["weakening_exponent"] = weakening_exponent
        param_dict["smooth_elbow"] = smooth_elbow
        param_dict["smooth_kappa"] = smooth_kappa
        param_dict["smooth_beta"] = smooth_beta

        self._param_dict.update(param_dict)

    def _effective_parameters(self):
        sigma = self.sigma
        epsilon = self.epsilon

        r_cut = self.r_cut if self.r_cut is not None else 1.5 * sigma
        weakening_inner = (
            self.weakening_inner if self.weakening_inner is not None else 1.3 * sigma
        )
        weakening_outer = (
            self.weakening_outer if self.weakening_outer is not None else 1.5 * sigma
        )

        if weakening_outer <= weakening_inner:
            raise ValueError("weakening_outer must be greater than weakening_inner")
        if weakening_outer > r_cut:
            raise ValueError("weakening_outer must be less than or equal to r_cut")

        weakening_exponent = self.weakening_exponent
        smooth_elbow = self.smooth_elbow
        smooth_kappa = self.smooth_kappa
        smooth_beta = self.smooth_beta

        return (
            sigma,
            epsilon,
            r_cut,
            weakening_inner,
            weakening_outer,
            weakening_exponent,
            smooth_elbow,
            smooth_kappa,
            smooth_beta,
        )

    def _apply_param_dict(self):
        # These forces accept a single coupled set of parameters. The constructor
        # passes them together, and set_params handles subsequent changes.
        pass

    def _setattr_param(self, attr, value):
        if not self._attached:
            super()._setattr_param(attr, value)
            return

        if attr in ("nlist", "reactive_type"):
            raise RuntimeError(f"{attr} cannot be set after scheduling.")

        previous = self._param_dict[attr]
        super()._setattr_param(attr, value)
        try:
            self._cpp_obj.set_params(*self._effective_parameters())
        except Exception:
            # Some checks depend on multiple parameters and run in C++.
            self._param_dict[attr] = previous
            self._cpp_obj.set_params(*self._effective_parameters())
            raise

    def _attach_hook(self):
        parameters = self._effective_parameters()
        if self.nlist._attached and self.nlist._simulation != self._simulation:
            warnings.warn(
                f"{self} is copying a neighbor list attached to another simulation.",
                RuntimeWarning,
            )
            self.nlist = copy.deepcopy(self.nlist)

        suffix = "" if isinstance(self._simulation.device, hoomd.device.CPU) else "GPU"
        cpp_cls = getattr(_md, self._cpp_class_name + suffix)
        self.nlist._attach(self._simulation)
        try:
            self._cpp_obj = cpp_cls(
                self._simulation.state._cpp_sys_def,
                self.nlist._cpp_obj,
                self.reactive_type,
                *parameters,
            )
        except Exception:
            self.nlist._detach()
            raise

    def _detach_hook(self):
        self.nlist._detach()


class ReactiveAH(ReactiveLJ):
    r"""Coordination-dependent Ashbaugh-Hatch force.

    The arguments have the same meaning as in `ReactiveLJ`. For each reactive
    pair, let :math:`u(r) = U_{LJ}(r) - U_{LJ}(r_{cut})`,
    :math:`r_m = 2^{1/6} \sigma`, and :math:`D = -u(r_m)`. With the same
    coordination weight :math:`W` as `ReactiveLJ`, the pair energy is

    .. math::

        U(r) = \begin{cases}
            u(r) + (1-W)D & r \le r_m, \\
            W u(r) & r_m < r < r_{cut}, \\
            0 & r \ge r_{cut}.
        \end{cases}

    The force includes derivatives of the coordination weight. The branches
    meet at the minimum without a Hermite smoothing window. The cutoff must
    exceed the minimum and include the full coordination window.

    {inherited}
    """

    __doc__ = inspect.cleandoc(__doc__).replace(
        "{inherited}", inspect.cleandoc(Force._doc_inherited)
    )

    _cpp_class_name = "ReactiveAHForceCompute"

    def __init__(
        self,
        nlist,
        reactive_type,
        sigma,
        epsilon,
        r_cut=None,
        weakening_inner=None,
        weakening_outer=None,
        weakening_exponent=4.0,
    ):
        super().__init__(
            nlist,
            reactive_type,
            sigma,
            epsilon,
            r_cut,
            weakening_inner,
            weakening_outer,
            weakening_exponent,
            smooth_elbow=False,
            smooth_kappa=0.0,
            smooth_beta=1.0,
        )

    def _effective_parameters(self):
        parameters = super()._effective_parameters()
        sigma, _, r_cut = parameters[:3]
        if r_cut <= 2 ** (1 / 6) * sigma:
            raise ValueError("ReactiveAH requires r_cut above the LJ minimum")
        if self.smooth_elbow or self.smooth_kappa != 0:
            raise ValueError("ReactiveAH does not use a Hermite smoothing window")
        return parameters


__all__ = [
    "LiuOConnorTersoff",
    "ReactiveAH",
    "ReactiveLJ",
    "RevCross",
    "SquareDensity",
    "Tersoff",
    "Triplet",
]
