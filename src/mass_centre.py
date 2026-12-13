"""Density contrast for a prescribed centre of mass in a convex DAMIT shape."""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def cells_for_mesh(triangles, level=2):
    """Fill the shape with tetrahedra and split each through its centroid."""
    cells = np.concatenate([np.zeros((len(triangles), 1, 3)), triangles], axis=1)
    for _ in range(level):
        centre = cells.mean(axis=1, keepdims=True)
        cells = np.concatenate([
            np.concatenate([centre, np.delete(cells, i, axis=1)], axis=1)
            for i in range(4)
        ])
    return cells


def minimum_contrast(cells, target, return_field=False):
    """Find a positive density field with the target COM and stable principal axis z."""
    volume = cell_volumes(cells)
    shifted = cells - target
    centres = shifted.mean(axis=1)
    total = shifted.sum(axis=1)
    second = (np.einsum("ni,nj->nij", total, total)
              + np.einsum("nki,nkj->nij", shifted, shifted)) / 20
    return _solve_contrast(volume, centres, second, target, return_field)


def cell_volumes(cells):
    a, b, c = (cells[:, 1:] - cells[:, :1]).transpose(1, 0, 2)
    volume = np.abs(np.einsum("ni,ni->n", a, np.cross(b, c)))
    return volume / volume.sum()


def _solve_contrast(volume, centres, second, target, return_field):
    # In units of the minimum density, impose 1 <= rho_i <= contrast.
    n = len(volume)
    base = sparse.hstack([sparse.eye(n), -np.ones((n, 1))], format="csr")
    equalities = np.column_stack([
        np.vstack([(volume[:, None] * centres).T, volume * second[:, :2, 2].T]),
        np.zeros(5),
    ])
    cuts = []
    cost = np.r_[np.zeros(n), 1.]
    for _ in range(20):
        upper = sparse.vstack([base, *cuts], format="csc")
        result = linprog(cost, A_ub=upper, b_ub=np.zeros(upper.shape[0]),
                         A_eq=equalities, b_eq=np.zeros(5),
                         bounds=(1., None), method="highs-ipm")
        if not result.success:
            raise RuntimeError(f"Density programme failed: {result.message}")
        mass = volume * result.x[:-1]
        mean_density = mass.sum()
        covariance = np.einsum("n,nij->ij", mass, second)
        # I_z must exceed both principal moments within the equatorial plane.
        equatorial = covariance[:2, :2] - np.eye(2) * covariance[2, 2]
        margins, axes = np.linalg.eigh(equatorial)
        if margins[0] >= -1e-7:
            recovered = (mass @ centres) / mean_density + target
            summary = recovered, float(result.x[-1]), float(margins[0] / mean_density)
            if return_field:
                return (*summary, result.x[:-1].copy())
            return summary
        axis = axes[:, 0]
        cut = -(np.einsum("i,nij,j->n", axis, second[:, :2, :2], axis) - second[:, 2, 2]) * volume
        cuts.append(sparse.csr_matrix(np.r_[cut, 0.][None, :]))
    raise RuntimeError("Principal-moment constraints failed to converge")
