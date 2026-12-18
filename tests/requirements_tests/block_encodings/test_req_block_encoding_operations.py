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

"""Requirement-based tests for BlockEncoding arithmetic, dagger and expectation_value.

Covers REQ-K-0080, REQ-K-0081, REQ-K-0082, REQ-K-0084, REQ-K-0011 and REQ-K-0012.

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.

Applying a block encoding of A to |psi> with apply_rus yields the normalized state A|psi>, so the expected
distribution is |A psi|**2 / ||A psi||**2. Without shots, terminal_sampling gives exact probabilities.
Only expectation_value works with shots, so its documented example is compared with a tolerance.
"""

import numpy as np
import pytest

from qrisp import QuantumFloat, h, ry, s, x
from qrisp.block_encodings import BlockEncoding
from qrisp.jasp import jaspify, terminal_sampling
from qrisp.operators import X, Y, Z

A_NON_HERMITIAN = np.array([[1, 2], [3, 4]])
PAULI_X = np.array([[0, 1], [1, 0]])
PAULI_Z = np.diag([1, -1])
PSI = [np.cos(np.pi / 6), np.sin(np.pi / 6)]
DOC_HAMILTONIAN = X(0) * X(1) + 0.5 * Z(0) * Z(1)
DOC_EXACT_EXPECTATION = 0.5 * np.cos(np.pi / 4)
SHOT_TOLERANCE = 0.08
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


def _one():
    qf = QuantumFloat(1)
    x(qf)
    return qf


def _plus():
    qf = QuantumFloat(1)
    h(qf)
    return qf


def _psi():
    """Prepare cos(pi/6)|0> + sin(pi/6)|1>, the same state as the vector PSI."""
    qf = QuantumFloat(1)
    ry(np.pi / 3, qf)
    return qf


def _plus_i():
    """Prepare (|0> + i|1>)/sqrt(2)."""
    qf = QuantumFloat(1)
    h(qf)
    s(qf)
    return qf


def _two_zeros():
    """Prepare two separate operands in |0>, one for each factor of a Kronecker product."""
    return QuantumFloat(1), QuantumFloat(1)


def _documented_prep(phi):
    """Operand preparation of the expectation_value documentation example."""
    qf = QuantumFloat(2)
    ry(phi, qf[0])
    return qf


@pytest.fixture
def be_z():
    """BlockEncoding of the Pauli operator Z(0)."""
    return BlockEncoding.from_operator(Z(0))


@pytest.fixture
def be_x():
    """BlockEncoding of the Pauli operator X(0)."""
    return BlockEncoding.from_operator(X(0))


class TestReqK0080Subtraction:
    """REQ-K-0080: The system supports subtraction (-) for BlockEncoding objects.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb
    """

    def test_z_minus_x_on_plus_state(self, be_z, be_x):
        """Normal case: (Z - X)|+> is proportional to |1>, so the result is 1 with certainty."""
        # Act
        result = _sample(be_z - be_x, _plus)

        # Assert
        assert result == pytest.approx({1: 1.0})

    def test_alphas_add_up(self, be_z, be_x):
        """Edge case: the difference of two encodings with alpha 1 has alpha 1 + 1 = 2."""
        # Act
        difference = be_z - be_x

        # Assert
        assert float(difference.alpha) == pytest.approx(2.0)

    def test_subtracting_a_number_is_rejected(self, be_z):
        """Error case: only BlockEncodings can be subtracted, BlockEncoding - 5 raises TypeError."""
        # Act / Assert
        with pytest.raises(TypeError, match="unsupported operand"):
            be_z - 5

    def test_difference_of_arrays_matches_numpy(self):
        """Variant: from_array(A) - from_array(X) on |0> gives the same distribution as (A - X)|0> in NumPy."""
        # Arrange
        difference = BlockEncoding.from_array(A_NON_HERMITIAN) - BlockEncoding.from_array(PAULI_X)

        # Act
        result = _sample(difference, _zero())

        # Assert
        assert result == pytest.approx(_expected(A_NON_HERMITIAN - PAULI_X, [1, 0]))

    def test_difference_equals_encoding_of_operator_difference(self, be_z, be_x):
        """Variant: be(Z) - be(X) gives the same result as be(Z - X) and as NumPy on a non-symmetric state."""
        # Act
        from_difference = _sample(be_z - be_x, _psi)
        from_operator = _sample(BlockEncoding.from_operator(Z(0) - X(0)), _psi)

        # Assert
        assert from_difference == pytest.approx(from_operator)
        assert from_difference == pytest.approx(_expected(PAULI_Z - PAULI_X, PSI))


class TestReqK0081ScalarMultiplication:
    """REQ-K-0081: The system supports scalar multiplication (*) for BlockEncoding objects.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb
    """

    def test_documented_scaled_sum(self):
        """Normal case: as documented, 2*be(H1) + be(H2) and be(H1)*2 + be(H2) give the same result as be(2*H1 + H2)."""
        # Arrange
        h1 = X(0) * X(1) + 0.2 * Y(0) * Y(1)
        h2 = Z(0) * Z(1) + X(2)
        be1 = BlockEncoding.from_operator(h1)
        be2 = BlockEncoding.from_operator(h2)

        # Act
        reference = _sample(BlockEncoding.from_operator(2 * h1 + h2), _zero(3))
        left = _sample(2 * be1 + be2, _zero(3))
        right = _sample(be1 * 2 + be2, _zero(3))

        # Assert
        assert left == pytest.approx(reference)
        assert right == pytest.approx(reference)

    def test_negative_scalar_changes_the_sum(self, be_z, be_x):
        """Edge case: on |+>, (-1)*Z + X gives 1 with certainty, while Z + X gives 0 with certainty."""
        # Act
        negative = _sample((-1) * be_z + be_x, _plus)
        positive = _sample(be_z + be_x, _plus)

        # Assert
        assert (negative, positive) == (pytest.approx({1: 1.0}), pytest.approx({0: 1.0}))

    def test_non_scalar_factors_are_rejected(self, be_z, be_x):
        """Error case: BlockEncoding * BlockEncoding raises TypeError and BlockEncoding * array raises ValueError."""
        # Act / Assert
        with pytest.raises(TypeError, match="unsupported operand"):
            be_z * be_x
        with pytest.raises(ValueError, match="Expected every coefficient to be a scalar"):
            be_z * np.array([1, 2])

    def test_alpha_scales_with_absolute_value(self, be_z):
        """Variant: alpha is multiplied by |c|, so 2, -3 and 1j give 2, 3 and 1, from left and from right."""
        # Act
        alphas = [float((factor * be_z).alpha) for factor in (2, -3, 1j)]

        # Assert
        assert alphas == pytest.approx([2.0, 3.0, 1.0])
        assert float((be_z * 2).alpha) == pytest.approx(2.0)


class TestReqK0082Negation:
    """REQ-K-0082: The system supports negation for BlockEncoding objects.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb
    """

    def test_negated_z_plus_x(self, be_z, be_x):
        """Normal case: -be(Z) + be(X) on |+> gives 1 with certainty, as (X - Z)|+> is proportional to |1>."""
        # Act
        result = _sample(-be_z + be_x, _plus)

        # Assert
        assert result == pytest.approx({1: 1.0})

    def test_negation_alone_is_a_global_sign(self, be_z):
        """Edge case: -Z alone only adds a global sign, so the distribution on |+> stays 0.5 and 0.5."""
        # Act
        result = _sample(-be_z, _plus)

        # Assert
        assert result == pytest.approx({0: 0.5, 1: 0.5})

    def test_alpha_is_unchanged(self, be_z):
        """Variant: negation keeps the scaling factor alpha at 1."""
        # Act
        negated = -be_z

        # Assert
        assert float(negated.alpha) == pytest.approx(1.0)

    def test_double_negation(self, be_z, be_x):
        """Variant: -(-be(Z)) + be(X) behaves like Z + X and gives 0 with certainty on |+>."""
        # Act
        result = _sample(-(-be_z) + be_x, _plus)

        # Assert
        assert result == pytest.approx({0: 1.0})


class TestReqK0084Kron:
    """REQ-K-0084: The system supports Kronecker products for BlockEncoding objects.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb
    """

    def test_x_kron_z_on_two_operands(self, be_x, be_z):
        """Normal case: X kron Z acts on two operands, X flips the first, Z leaves the second at 0."""
        # Arrange
        product = be_x.kron(be_z)

        # Act
        result = _sample(product, _two_zeros)

        # Assert
        assert product.num_ops == 2
        assert result == pytest.approx({(1, 0): 1.0})

    def test_alphas_multiply(self):
        """Edge case: the Kronecker product of alpha 2 and alpha 3 has alpha 6."""
        # Arrange
        left = BlockEncoding.from_operator(2 * Z(0))
        right = BlockEncoding.from_operator(3 * X(0))

        # Act
        product = left.kron(right)

        # Assert
        assert float(product.alpha) == pytest.approx(6.0)

    def test_one_operand_is_not_enough(self, be_x, be_z):
        """Error case: the product needs two operands, preparing only one raises ValueError."""
        # Act / Assert
        with pytest.raises(ValueError, match="expected 2 operands, but got 1"):
            _sample(be_x.kron(be_z), _zero())

    def test_kron_of_array_matches_numpy(self, be_x):
        """Variant: from_array(A) kron X on |0>|0> gives A|0> = (1, 3) on the first operand and 1 on the second."""
        # Arrange
        product = BlockEncoding.from_array(A_NON_HERMITIAN).kron(be_x)

        # Act
        result = _sample(product, _two_zeros)

        # Assert
        assert result == pytest.approx({(0, 1): 0.1, (1, 1): 0.9})


class TestReqK0011Dagger:
    """REQ-K-0011: The system provides the helper function BlockEncoding.dagger.

    Source: reference/Block Encodings/BlockEncoding.rst
    """

    def test_dagger_of_real_matrix(self):
        """Normal case: the dagger of [[1, 2], [3, 4]] maps |0> to (1, 2), unlike the original with (1, 3)."""
        # Arrange
        be = BlockEncoding.from_array(A_NON_HERMITIAN)

        # Act
        result = _sample(be.dagger(), _zero())

        # Assert
        assert result == pytest.approx(_expected(A_NON_HERMITIAN.T, [1, 0]))
        assert result != pytest.approx(_sample(be, _zero()))

    def test_alpha_is_unchanged(self):
        """Edge case: as documented, the dagger keeps the scaling factor alpha of 7."""
        # Act
        dagger = BlockEncoding.from_array(A_NON_HERMITIAN).dagger()

        # Assert
        assert float(dagger.alpha) == pytest.approx(7.0)

    def test_dagger_is_conjugate_transpose(self):
        """Variant: for complex A on (|0> + i|1>)/sqrt(2) the dagger gives 0 for sure, a plain transpose would not."""
        # Arrange
        matrix = np.array([[1, 1j], [1, 1]])
        state = np.array([1, 1j]) / np.sqrt(2)

        # Act
        result = _sample(BlockEncoding.from_array(matrix).dagger(), _plus_i)

        # Assert
        assert result == pytest.approx(_expected(matrix.conj().T, state))
        assert result == pytest.approx({0: 1.0})
        assert _expected(matrix.T, state) != pytest.approx({0: 1.0})

    def test_double_dagger_gives_original(self):
        """Variant: applying dagger twice gives the original distribution 0.1 and 0.9 back."""
        # Arrange
        be = BlockEncoding.from_array(A_NON_HERMITIAN)

        # Act
        result = _sample(be.dagger().dagger(), _zero())

        # Assert
        assert result == pytest.approx(_expected(A_NON_HERMITIAN, [1, 0]))


class TestReqK0012ExpectationValue:
    """REQ-K-0012: The system provides the helper function BlockEncoding.expectation_value.

    Source: reference/Block Encodings/BlockEncoding.rst
    """

    def test_z_on_basis_states(self, be_z):
        """Normal case: the expectation value of Z is +1 on |0> and -1 on |1>."""
        # Act
        on_zero = be_z.expectation_value(_zero(), shots=1000)()
        on_one = be_z.expectation_value(_one, shots=1000)()

        # Assert
        assert (float(on_zero), float(on_one)) == pytest.approx((1.0, -1.0))

    def test_result_is_scaled_back_by_alpha(self):
        """Edge case: for 2*Z on |0> the result is 2, so the scaling factor alpha is already taken into account."""
        # Arrange
        be = BlockEncoding.from_operator(2 * Z(0))

        # Act
        value = be.expectation_value(_zero(), shots=1000)()

        # Assert
        assert float(value) == pytest.approx(2.0)

    def test_invalid_arguments_are_rejected(self, be_z):
        """Error case: a non-callable operand_prep raises TypeError and zero shots raise ValueError."""
        # Act / Assert
        with pytest.raises(TypeError, match="Expected 'operand_prep' to be a callable"):
            be_z.expectation_value(5)
        with pytest.raises(ValueError, match="'shots' must be a positive integer"):
            be_z.expectation_value(_zero(), shots=0)()

    def test_documented_example_in_standard_mode(self):
        """Variant: the documented example in standard mode returns a NumPy float close to 0.5*cos(pi/4) = 0.354."""
        # Arrange
        be = BlockEncoding.from_operator(DOC_HAMILTONIAN)

        # Act
        value = be.expectation_value(_documented_prep, shots=10000)(np.pi / 4)

        # Assert
        assert isinstance(value, np.floating)
        assert float(value) == pytest.approx(DOC_EXACT_EXPECTATION, abs=SHOT_TOLERANCE)

    def test_documented_example_in_jasp_mode(self):
        """Variant: the documented Jasp example also returns a value close to 0.354."""

        # Arrange
        @jaspify(terminal_sampling=True)
        def main(be):
            return be.expectation_value(_documented_prep, shots=10000)(np.pi / 4)

        # Act
        value = main(BlockEncoding.from_operator(DOC_HAMILTONIAN))

        # Assert
        assert float(value) == pytest.approx(DOC_EXACT_EXPECTATION, abs=SHOT_TOLERANCE)
