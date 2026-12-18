# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

"""Requirement-based tests for BlockEncoding.from_array, from_operator and from_lcu (REQ-K-0098 to REQ-K-0100).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.

Applying a block encoding of A to |psi> with apply_rus yields the normalized state A|psi>, so the expected
distribution is |A psi|**2 / ||A psi||**2. Without shots, terminal_sampling gives exact probabilities.
"""

import numpy as np
import pytest
from scipy.sparse import csr_array, csr_matrix

from qrisp import QuantumFloat, gphase, h, ry, x, z
from qrisp.block_encodings import BlockEncoding
from qrisp.jasp import terminal_sampling
from qrisp.operators import X, Y, Z, a, c

A_DOC = np.array([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
A_NON_HERMITIAN = np.array([[1, 2], [3, 4]])
PSI = [np.cos(np.pi / 6), np.sin(np.pi / 6)]
TOLERANCE = 1e-6


def _sample(block_encoding, operand_prep):
    """Apply the block encoding with apply_rus and return the exact distribution without zero entries."""

    @terminal_sampling
    def main(be):
        return be.apply_rus(operand_prep)()

    return {key: float(p) for key, p in main(block_encoding).items() if p > TOLERANCE}


def _expected(matrix, state):
    """Calculate the distribution |A psi|**2 / ||A psi||**2 with NumPy, without zero entries."""
    amplitudes = np.asarray(matrix, dtype=complex) @ np.asarray(state, dtype=complex)
    probabilities = np.abs(amplitudes) ** 2 / np.sum(np.abs(amplitudes) ** 2)
    return {index: float(p) for index, p in enumerate(probabilities) if p > TOLERANCE}


def _zero(size=1):
    """Return a preparation function for the state |0> on size qubits."""
    return lambda: QuantumFloat(size)


def _plus():
    qf = QuantumFloat(1)
    h(qf)
    return qf


def _psi():
    """Prepare cos(pi/6)|0> + sin(pi/6)|1>, the same state as the vector PSI."""
    qf = QuantumFloat(1)
    ry(np.pi / 3, qf)
    return qf


def _identity(qv):
    pass


def _shift_up(qv):
    """Unitary V of the documented Laplace operator with V|k> = -|k + 1 mod N>."""
    qv += 1
    gphase(np.pi, qv[0])


def _shift_down(qv):
    """Unitary V_dg of the documented Laplace operator with V_dg|k> = -|k - 1 mod N>."""
    qv -= 1
    gphase(np.pi, qv[0])


def _flip(qv):
    x(qv)


def _phase_flip(qv):
    z(qv)


class TestReqK0098FromArray:
    """REQ-K-0098: The system provides from_array to construct BlockEncodings from NumPy arrays or matrices.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb, general/tutorial/BE_tutorial/index.rst
    """

    def test_documented_matrix_on_zero_state(self):
        """Normal case: the documented 4x4 matrix applied to |0> gives the same distribution as A|0> in NumPy."""
        # Arrange
        be = BlockEncoding.from_array(A_DOC)

        # Act
        result = _sample(be, _zero(2))

        # Assert
        assert result == pytest.approx(_expected(A_DOC, [1, 0, 0, 0]))

    def test_alpha_and_hermitian_flag(self):
        """Edge case: [[1, 2], [3, 4]] = 2.5 I + 2.5 X - 0.5i Y - 1.5 Z, so alpha is 7 and it is not Hermitian."""
        # Act
        be = BlockEncoding.from_array(A_NON_HERMITIAN)

        # Assert
        assert float(be.alpha) == pytest.approx(7.0)
        assert be.is_hermitian is False
        assert BlockEncoding.from_array(A_DOC).is_hermitian is True

    def test_invalid_shapes_are_rejected(self):
        """Error case: a 3x3 matrix is no power of two and a 2x4 matrix is not square, both raise ValueError."""
        # Act / Assert
        with pytest.raises(ValueError, match="must be a power of two"):
            BlockEncoding.from_array(np.eye(3))
        with pytest.raises(ValueError, match="must be square"):
            BlockEncoding.from_array(np.ones((2, 4)))

    def test_non_hermitian_matrix_dense_and_csr_matrix(self):
        """Variant: [[1, 2], [3, 4]] on |0> gives 0.1 and 0.9 like NumPy, for a dense array and a scipy csr_matrix."""
        # Arrange
        expected = _expected(A_NON_HERMITIAN, [1, 0])

        # Act
        dense = _sample(BlockEncoding.from_array(A_NON_HERMITIAN), _zero())
        sparse = _sample(BlockEncoding.from_array(csr_matrix(A_NON_HERMITIAN)), _zero())

        # Assert
        assert dense == pytest.approx(expected)
        assert sparse == pytest.approx(expected)

    def test_diagonal_matrix_weights_uniform_superposition(self):
        """Variant: diag(1, 2, 3, 4) on the uniform superposition gives the weights 1, 4, 9, 16 divided by 30."""

        # Arrange
        def uniform():
            qf = QuantumFloat(2)
            h(qf)
            return qf

        be = BlockEncoding.from_array(np.diag([1, 2, 3, 4]))

        # Act
        result = _sample(be, uniform)

        # Assert
        assert result == pytest.approx({0: 1 / 30, 1: 4 / 30, 2: 9 / 30, 3: 16 / 30})

    @pytest.mark.xfail(
        reason=(
            "from_array documents csr_array as accepted type, but QubitOperator.from_matrix only accepts "
            "ndarray and csr_matrix and raises 'Cannot construct QubitOperator from type csr_array'."
        ),
        strict=True,
    )
    def test_documented_csr_array_input(self):
        """Finding: a scipy csr_array is a documented input type, but from_array raises an exception for it."""
        # Act
        result = _sample(BlockEncoding.from_array(csr_array(A_NON_HERMITIAN)), _zero())

        # Assert
        assert result == pytest.approx(_expected(A_NON_HERMITIAN, [1, 0]))


class TestReqK0099FromOperator:
    """REQ-K-0099: The system provides from_operator to build BlockEncodings from operators including Hamiltonians.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb, general/tutorial/BE_tutorial/index.rst
    """

    def test_documented_heisenberg_hamiltonian(self):
        """Normal case: the documented Heisenberg example yields 9/14, 4/14 and 1/14 for the values 0, 2 and 1."""

        # Arrange
        def operand_prep():
            operand = QuantumFloat(4)
            h(operand[0])
            return operand

        hamiltonian = sum(X(i) * X(i + 1) + Y(i) * Y(i + 1) + Z(i) * Z(i + 1) for i in range(3))
        be = BlockEncoding.from_operator(hamiltonian)

        # Act
        result = _sample(be, operand_prep)

        # Assert
        assert result == pytest.approx({0: 9 / 14, 2: 4 / 14, 1: 1 / 14})

    def test_single_pauli_operator(self):
        """Edge case: the single Pauli X(0) has alpha 1 and maps |0> to |1> with certainty."""
        # Act
        be = BlockEncoding.from_operator(X(0))

        # Assert
        assert float(be.alpha) == pytest.approx(1.0)
        assert _sample(be, _zero()) == pytest.approx({1: 1.0})

    def test_alpha_is_sum_of_absolute_coefficients(self):
        """Variant: X(0)X(1) + 0.2 Y(0)Y(1) has alpha 1.2 and is Hermitian, X(0) + iY(0) is not Hermitian."""
        # Act
        hermitian = BlockEncoding.from_operator(X(0) * X(1) + 0.2 * Y(0) * Y(1))
        non_hermitian = BlockEncoding.from_operator(X(0) + 1j * Y(0))

        # Assert
        assert float(hermitian.alpha) == pytest.approx(1.2)
        assert (hermitian.is_hermitian, non_hermitian.is_hermitian) == (True, False)

    def test_fermionic_number_operator(self):
        """Variant: a FermionicOperator is accepted, the number operator c(0)a(0) projects |+> onto state 1."""
        # Arrange
        be = BlockEncoding.from_operator(c(0) * a(0))

        # Act
        result = _sample(be, _plus)

        # Assert
        assert result == pytest.approx({1: 1.0})


class TestReqK0100FromLcu:
    """REQ-K-0100: The system provides from_lcu to construct BlockEncodings from linear combinations of unitaries.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb, general/tutorial/BE_tutorial/index.rst
    """

    def test_documented_laplace_operator(self):
        """Normal case: the documented 1D Laplace operator 2I - V - V_dg on |0> gives 4/6, 1/6, 1/6 and alpha 4."""
        # Arrange
        be = BlockEncoding.from_lcu(np.array([2.0, 1.0, 1.0]), [_identity, _shift_up, _shift_down])

        # Act
        result = _sample(be, _zero(3))

        # Assert
        assert float(be.alpha) == pytest.approx(4.0)
        assert result == pytest.approx({0: 4 / 6, 1: 1 / 6, 7: 1 / 6})

    def test_single_unitary(self):
        """Edge case: a combination of only one unitary X with coefficient 1 behaves like X itself."""
        # Arrange
        be = BlockEncoding.from_lcu(np.array([1.0]), [_flip])

        # Act
        result = _sample(be, _zero())

        # Assert
        assert result == pytest.approx({1: 1.0})

    def test_single_unitary_with_complex_coefficient_is_rejected(self):
        """Error case: as documented, a single unitary with a complex coefficient raises ValueError."""
        # Act / Assert
        with pytest.raises(ValueError, match="the coefficient must be real"):
            BlockEncoding.from_lcu(np.array([1j]), [_flip])

    def test_negative_coefficient_changes_result(self):
        """Variant: I - 0.5 Z and I + 0.5 Z on the same state give different results, each matching NumPy."""
        # Arrange
        minus = BlockEncoding.from_lcu(np.array([1.0, -0.5]), [_identity, _phase_flip])
        plus = BlockEncoding.from_lcu(np.array([1.0, 0.5]), [_identity, _phase_flip])
        pauli_z = np.diag([1, -1])

        # Act
        minus_result = _sample(minus, _psi)
        plus_result = _sample(plus, _psi)

        # Assert
        assert minus_result == pytest.approx(_expected(np.eye(2) - 0.5 * pauli_z, PSI))
        assert plus_result == pytest.approx(_expected(np.eye(2) + 0.5 * pauli_z, PSI))
