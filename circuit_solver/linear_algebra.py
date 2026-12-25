"""Hand-written Gaussian elimination with partial pivoting.

Written in pure Python without numpy so every step can be printed like an exam
solution and explained line by line in a viva.
"""

from circuit_solver.errors import SingularMatrixError
from circuit_solver.models import EliminationStep, GaussianResult
from circuit_solver.units import format_number


def _copy_matrix(matrix: list[list[float | complex]]) -> list[list[float | complex]]:
    """Return a deep copy of a 2D list of numbers."""
    return [list(row) for row in matrix]


def gaussian_elimination(
    matrix_a: list[list[float | complex]],
    vector_b: list[float | complex],
    unknown_names: list[str] | None = None,
    pivot_tolerance: float = 1e-14,
) -> GaussianResult:
    """Solve the linear system A * x = b using Gaussian elimination with partial pivoting.

    Steps performed:
      1. Build the augmented matrix [A | b].
      2. For each column, pick the row at or below the diagonal with the largest
         absolute value in that column (partial pivoting) and swap rows if needed.
      3. Eliminate all entries below the pivot to produce an upper-triangular matrix.
      4. Solve from bottom row to top row using back-substitution.

    The numbers may be real (DC) or complex (AC); |x| is the magnitude either way.
    `pivot_tolerance` is relative to the largest original entry of each column, so tiny
    conductances (very large resistors) are not mistaken for zero.
    """
    n = len(matrix_a)
    if n == 0:
        raise ValueError("Linear system is empty (0 equations).")
    if len(vector_b) != n:
        raise ValueError(
            f"Matrix A has {n} rows, but vector b has {len(vector_b)} entries."
        )
    for row in matrix_a:
        if len(row) != n:
            raise ValueError("Matrix A must be square.")

    names = unknown_names if unknown_names is not None else [f"x{i + 1}" for i in range(n)]

    # Step 1: Build augmented matrix [A | b]
    aug: list[list[float | complex]] = []
    for i in range(n):
        aug.append(list(matrix_a[i]) + [vector_b[i]])
    zero_limits = [
        pivot_tolerance * max(abs(matrix_a[r][c]) for r in range(n)) for c in range(n)
    ]

    initial_augmented = _copy_matrix(aug)
    steps: list[EliminationStep] = []

    # Step 2 & 3: Forward elimination with partial pivoting
    for col in range(n):
        # Find row >= col with maximum |aug[row][col]|
        pivot_row = col
        max_abs = abs(aug[col][col])
        for candidate_row in range(col + 1, n):
            candidate_abs = abs(aug[candidate_row][col])
            if candidate_abs > max_abs:
                max_abs = candidate_abs
                pivot_row = candidate_row

        # If largest available pivot is effectively zero, the matrix is singular
        if max_abs <= zero_limits[col]:
            # Check if any remaining row has all-zero coefficients but non-zero RHS
            for r in range(col, n):
                all_zero_lhs = all(abs(aug[r][c]) <= zero_limits[c] for c in range(n))
                if all_zero_lhs and abs(aug[r][n]) > 1e-9:
                    raise SingularMatrixError(
                        "Singular matrix (inconsistent equations): conflicting sources "
                        "or constraints mean this circuit has no valid physical solution."
                    )
            raise SingularMatrixError(
                "Singular matrix: the circuit equations are not independent, so voltages "
                "or currents cannot be uniquely determined. Check for dependent loops, "
                "floating nodes, or redundant ideal sources."
            )

        # Swap current row with pivot_row if needed
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
            steps.append(
                EliminationStep(
                    description=(
                        f"Pivot column {col + 1}: swap R{col + 1} <-> R{pivot_row + 1} "
                        f"(largest pivot = {format_number(aug[col][col])})"
                    ),
                    column=col,
                    augmented_matrix=_copy_matrix(aug),
                )
            )

        # Eliminate entries below the pivot in `col`
        pivot_val = aug[col][col]
        for row in range(col + 1, n):
            if abs(aug[row][col]) <= zero_limits[col]:
                aug[row][col] = 0.0
                continue

            factor = aug[row][col] / pivot_val
            for k in range(col, n + 1):
                aug[row][k] = aug[row][k] - factor * aug[col][k]
            # Force exact 0.0 at eliminated position to avoid floating-point residue
            aug[row][col] = 0.0

            steps.append(
                EliminationStep(
                    description=(
                        f"Eliminate column {col + 1} in R{row + 1}: "
                        f"R{row + 1} <- R{row + 1} - ({format_number(factor)}) * R{col + 1}"
                    ),
                    column=col,
                    augmented_matrix=_copy_matrix(aug),
                )
            )

    # Step 4: Back-substitution from last row up to first row
    solution = [0.0] * n
    back_steps: list[str] = []

    for row in range(n - 1, -1, -1):
        rhs = aug[row][n]
        known_sum = 0.0
        substituted_terms: list[str] = []

        for col in range(row + 1, n):
            coeff = aug[row][col]
            if coeff != 0:
                known_sum += coeff * solution[col]
                substituted_terms.append(f"({format_number(coeff)})*({format_number(solution[col])})")

        diag = aug[row][row]
        val = (rhs - known_sum) / diag
        if abs(val) < 1e-15:
            val = 0.0
        solution[row] = val

        if substituted_terms:
            sub_expr = " + ".join(substituted_terms)
            back_steps.append(
                f"Row {row + 1}: {names[row]} = ({format_number(rhs)} - [{sub_expr}]) "
                f"/ ({format_number(diag)}) = {format_number(val)}"
            )
        else:
            back_steps.append(
                f"Row {row + 1}: {names[row]} = ({format_number(rhs)}) "
                f"/ ({format_number(diag)}) = {format_number(val)}"
            )

    return GaussianResult(
        solution=solution,
        initial_augmented=initial_augmented,
        steps=steps,
        back_substitution_steps=back_steps,
    )
