"""Tests for Part 2: Hand-written Gaussian elimination checked against numpy."""

import ast
from pathlib import Path

import numpy as np
import pytest

from circuit_solver.errors import SingularMatrixError
from circuit_solver.linear_algebra import gaussian_elimination


def test_linear_algebra_does_not_import_numpy() -> None:
    """Verify numpy is NEVER imported in the solver package itself."""
    pkg_dir = Path(__file__).resolve().parent.parent / "circuit_solver"
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("numpy"), f"numpy imported in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("numpy"), f"numpy imported in {py_file}"


def test_zero_on_diagonal_requires_partial_pivoting() -> None:
    """MNA matrices often have 0 on the diagonal in voltage-source rows!"""
    # Typical MNA system: V1=10V, R1=2 Ohm across node 1 and 0
    # Equation 1 (KCL at 1): (1/2)*V(1) + 1*I(V1) = 0
    # Equation 2 (V1 constraint): 1*V(1) + 0*I(V1) = 10
    # If row 1 had 0 on diagonal:
    a = [
        [0.0, 1.0],
        [1.0, 0.5],
    ]
    b = [2.0, 10.0]
    res = gaussian_elimination(a, b, ["V(1)", "I(V1)"])
    expected = np.linalg.solve(np.array(a), np.array(b))
    assert res.solution == pytest.approx(expected.tolist(), rel=1e-11, abs=1e-12)
    assert any("swap" in step.description for step in res.steps)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 6, 8])
def test_gaussian_elimination_matches_numpy_across_sizes(size: int) -> None:
    rng = np.random.default_rng(seed=100 + size)
    # Construct a well-conditioned matrix with mixed MNA-like entries
    mat = rng.uniform(-10.0, 10.0, size=(size, size)) + np.eye(size) * 5.0
    rhs = rng.uniform(-20.0, 20.0, size=size)

    res = gaussian_elimination(mat.tolist(), rhs.tolist())
    np_sol = np.linalg.solve(mat, rhs)
    assert res.solution == pytest.approx(np_sol.tolist(), rel=1e-10, abs=1e-11)


def test_ill_scaled_mna_conductances_match_numpy() -> None:
    """Partial pivoting maintains accuracy when conductances span 1e-6 to 1.0 (1 MOhm & 1 Ohm)."""
    a = [
        [1e-6, -1e-6, 1.0],
        [-1e-6, 1.0 + 1e-6, 0.0],
        [1.0, 0.0, 0.0],
    ]
    b = [0.0, 0.0, 12.0]
    res = gaussian_elimination(a, b, ["V(1)", "V(2)", "I(V1)"])
    np_sol = np.linalg.solve(np.array(a), np.array(b))
    assert res.solution == pytest.approx(np_sol.tolist(), rel=1e-10, abs=1e-12)


def test_singular_dependent_matrix_raises_plain_english_error() -> None:
    a = [
        [1.0, -1.0],
        [2.0, -2.0],
    ]
    b = [4.0, 8.0]
    with pytest.raises(SingularMatrixError, match=r"Singular matrix"):
        gaussian_elimination(a, b)


def test_inconsistent_matrix_raises_plain_english_error() -> None:
    a = [
        [1.0, 1.0],
        [1.0, 1.0],
    ]
    b = [3.0, 7.0]
    with pytest.raises(SingularMatrixError, match=r"inconsistent equations"):
        gaussian_elimination(a, b)
