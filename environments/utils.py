import numpy as np
import dedalus.public as d3
import logging

logger = logging.getLogger(__name__)


def stratified_shear_evp(
    Lx, Lz, Nx, Nz, Rib, Re, Pr, dtype, nx_evp, Nev, target, print_ranks=False
):
    R = np.sqrt(Pr)

    # Bases
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=dtype)
    xbasis = d3.Fourier(coords["x"], size=Nx, bounds=(0, Lx), dtype=dtype)
    zbasis = d3.ChebyshevT(coords["z"], size=Nz, bounds=(-Lz / 2, Lz / 2))

    # Fields
    s = dist.Field(name="s")
    u0 = dist.VectorField(coords, name="u0", bases=zbasis)
    b0 = dist.Field(name="b0", bases=zbasis)
    p = dist.Field(name="p", bases=(xbasis, zbasis))
    b = dist.Field(name="b", bases=(xbasis, zbasis))
    u = dist.VectorField(coords, name="u", bases=(xbasis, zbasis))
    tau_p = dist.Field(name="tau_p")
    tau_b1 = dist.Field(name="tau_b1", bases=xbasis)
    tau_b2 = dist.Field(name="tau_b2", bases=xbasis)
    tau_u1 = dist.VectorField(coords, name="tau_u1", bases=xbasis)
    tau_u2 = dist.VectorField(coords, name="tau_u2", bases=xbasis)

    # Substitutions
    x, z = dist.local_grids(xbasis, zbasis)
    ex, ez = coords.unit_vector_fields(dist)
    lift_basis = zbasis.derivative_basis(1)
    lift = lambda A: d3.Lift(A, lift_basis, -1)
    grad_u = d3.grad(u) + ez * lift(tau_u1)  # First-order reduction
    grad_b = d3.grad(b) + ez * lift(tau_b1)  # First-order reduction
    dz = lambda A: d3.Differentiate(A, coords["z"])
    ux = ex @ u
    uz = ez @ u
    dt = lambda A: s * A

    # Backgrounds
    u0["g"][0] = np.tanh(z)
    b0["g"] = -np.tanh(R * z)

    # Problem
    problem = d3.EVP(
        [p, b, u, tau_p, tau_b1, tau_b2, tau_u1, tau_u2],
        eigenvalue=s,
        namespace=locals(),
    )
    problem.add_equation("trace(grad_u) + tau_p = 0")
    problem.add_equation(
        "dt(b) - (1/Re/Pr)*div(grad_b) + lift(tau_b2) + u0@grad(b) + u@grad(b0) = 0"
    )
    problem.add_equation(
        "dt(u) - (1/Re)*div(grad_u) + grad(p) + lift(tau_u2) + Rib*b*ez + u0@grad(u) + u@grad(u0) = 0"
    )
    # No flux
    problem.add_equation("dz(b)(z=-Lz/2) = 0")
    problem.add_equation("dz(b)(z=+Lz/2) = 0")
    # No penetration
    problem.add_equation("uz(z=-Lz/2) = 0")
    problem.add_equation("uz(z=+Lz/2) = 0")
    # No stress
    problem.add_equation("dz(ux)(z=-Lz/2) = 0")
    problem.add_equation("dz(ux)(z=+Lz/2) = 0")
    # Pressure gauge
    problem.add_equation("integ(p) = 0")

    # Solver with matrices for specified group
    solver = problem.build_solver()
    if (nx_evp, None) in solver.subproblems_by_group:
        sp = [solver.subproblems_by_group[(nx_evp, None)]]
    else:
        sp = []
    solver.build_matrices(sp)
    if print_ranks:
        solver.print_subproblem_ranks(sp, target=target)

    # Solve EVP
    if sp:
        solver.solve_sparse(sp[0], N=Nev, target=target)
        index = np.argmax(solver.eigenvalues.real)
        solver.set_state(index)
        logger.info(f"Eigenvalue: {solver.eigenvalues[index]}")

    return solver.state
