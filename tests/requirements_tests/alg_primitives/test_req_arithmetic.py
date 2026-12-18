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

"""Requirement-based tests for quantum adders and QuantumFloat multiplication (REQ-K-0085 to REQ-K-0097).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import pytest

from qrisp import (
    QuantumBool,
    QuantumFloat,
    control,
    cuccaro_adder,
    fourier_adder,
    gidney_adder,
    h,
    hybrid_mult,
    inpl_adder_test,
    multi_measurement,
    qcla,
    remaud_adder,
)
from qrisp.misc.exceptions import QrispDeprecationWarning

QCLA_DEPRECATION = "deprecated"


def _add(adder, a_value, b_value, size=4):
    """Encode both values, run the adder in place and return both QuantumFloats."""
    a = QuantumFloat(size)
    b = QuantumFloat(size)
    a[:] = a_value
    b[:] = b_value
    adder(a, b)
    return a, b


def _control_after_adding_zero(adder):
    """Measure the control qubit after a controlled addition of 0 between two Hadamard gates.

    Adding 0 changes nothing, so the control returns to False unless the adder introduces a relative phase.
    """
    control_bool = QuantumBool()
    zero = QuantumFloat(1)
    target = QuantumFloat(1)
    target[:] = 1
    h(control_bool)
    with control(control_bool):
        adder(zero, target)
    h(control_bool)
    return control_bool.get_measurement()


def _remaud(a_value, b_value, size=4):
    """Add a_value onto b_value with remaud_adder and return the joint distribution of a, b and the carry."""
    a = QuantumFloat(size)
    b = QuantumFloat(size)
    carry = QuantumBool()
    a[:] = a_value
    b[:] = b_value
    remaud_adder(a, b, carry)
    return multi_measurement([a, b, carry])


def _factors(x_value, y_value, size=3, signed=False):
    x = QuantumFloat(size, signed=signed)
    y = QuantumFloat(size, signed=signed)
    x[:] = x_value
    y[:] = y_value
    return x, y


class TestReqK0085FourierAdder:
    """REQ-K-0085: The system provides the adder implementation fourier_adder.

    Source: general/tutorial/FT_compilation.ipynb
    """

    def test_fourier_adder_adds_in_place(self):
        """Normal case: as documented, b = 5 becomes 9 after adding a = 4, and a stays 4."""
        # Arrange / Act
        a, b = _add(fourier_adder, 4, 5)

        # Assert
        assert b.get_measurement() == {9: 1.0}
        assert a.get_measurement() == {4: 1.0}

    def test_fourier_adder_wraps_around_on_overflow(self):
        """Edge case: on 4 qubits 15 + 1 = 16 does not fit and wraps around to 0."""
        # Arrange / Act
        _, b = _add(fourier_adder, 1, 15)

        # Assert
        assert b.get_measurement() == {0: 1.0}

    def test_fourier_adder_rejects_larger_summand(self):
        """Error case: a 5 qubit summand cannot be added onto a 3 qubit target."""
        # Arrange
        a = QuantumFloat(5)
        b = QuantumFloat(3)

        # Act / Assert
        with pytest.raises(Exception, match="Tried to add QuantumFloat of higher precision"):
            fourier_adder(a, b)

    def test_fourier_adder_passes_qrisp_adder_test_suite(self):
        """Variant: the adder passes inpl_adder_test (sizes 1 to 6, superposition, phases, control)."""
        # Arrange
        adder = fourier_adder

        # Act / Assert
        inpl_adder_test(adder)


class TestReqK0086CuccaroAdder:
    """REQ-K-0086: The system provides the adder implementation cucarro_adder (implemented as cuccaro_adder).

    Source: general/tutorial/FT_compilation.ipynb
    """

    def test_cuccaro_adder_adds_in_place(self):
        """Normal case: b = 5 becomes 9 after adding a = 4."""
        # Arrange / Act
        _, b = _add(cuccaro_adder, 4, 5)

        # Assert
        assert b.get_measurement() == {9: 1.0}

    def test_carry_in_adds_one_more(self):
        """Edge case: as documented, a set carry-in adds an extra 1, so 2 + 3 + 1 = 6."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)
        carry_in = QuantumBool()
        a[:] = 2
        b[:] = 3
        carry_in[:] = True

        # Act
        cuccaro_adder(a, b, c_in=carry_in)

        # Assert
        assert b.get_measurement() == {6: 1.0}

    def test_classical_target_is_rejected(self):
        """Error case: as documented, the second argument must be quantum, because the sum is stored in it."""
        # Arrange
        a = QuantumFloat(3)

        # Act / Assert
        with pytest.raises(ValueError, match="The second argument must be of type QuantumVariable"):
            cuccaro_adder(a, 4)

    def test_cuccaro_adder_passes_qrisp_adder_test_suite(self):
        """Variant: as in the inpl_adder_test documentation, the Cuccaro adder passes all checks."""
        # Arrange
        adder = cuccaro_adder

        # Act / Assert
        inpl_adder_test(adder)


class TestReqK0087GidneyAdder:
    """REQ-K-0087: The system provides the adder implementation gidney_adder.

    Source: general/tutorial/FT_compilation.ipynb
    """

    def test_gidney_adder_adds_in_place(self):
        """Normal case: as documented, b = 5 becomes 9 after adding a = 4."""
        # Arrange / Act
        _, b = _add(gidney_adder, 4, 5)

        # Assert
        assert b.get_measurement() == {9: 1.0}

    def test_carry_out_receives_overflow(self):
        """Edge case: 15 + 1 wraps around to 0 and the carry-out qubit receives the overflow."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)
        carry_out = QuantumBool()
        a[:] = 1
        b[:] = 15

        # Act
        gidney_adder(a, b, c_out=carry_out)

        # Assert
        assert multi_measurement([b, carry_out]) == {(0, True): 1.0}

    def test_two_classical_inputs_are_rejected(self):
        """Error case: as documented, at least the target must be quantum, two integers are rejected."""
        # Arrange
        a, b = 3, 4

        # Act / Assert
        with pytest.raises(ValueError, match="expects inputs to be either classical-quantum"):
            gidney_adder(a, b)

    def test_classical_summand_uses_semi_classical_path(self):
        """Variant: as documented, a classical summand 3 is added to b = 5 without encoding it into qubits."""
        # Arrange
        b = QuantumFloat(4)
        b[:] = 5

        # Act
        gidney_adder(3, b)

        # Assert
        assert b.get_measurement() == {8: 1.0}

    @pytest.mark.xfail(
        reason=(
            "The controlled quantum-quantum gidney_adder adds a relative phase of -1 to some basis states. "
            "Adding 0 under control should be the identity, but the phase flips the control qubit after the "
            "second Hadamard. inpl_adder_test reports the same as 'faulty phase shift'."
        ),
        strict=True,
    )
    def test_controlled_addition_of_zero_keeps_control_unchanged(self):
        """Finding: adding 0 under control in superposition must not disturb the control qubit."""
        # Arrange
        adder = gidney_adder

        # Act
        control_result = _control_after_adding_zero(adder)

        # Assert
        assert control_result == {False: 1.0}


class TestReqK0088Qcla:
    """REQ-K-0088: The system provides the adder implementation qcla.

    Source: general/tutorial/FT_compilation.ipynb
    """

    def test_qcla_adds_in_place(self):
        """Normal case: as documented, b = 15 becomes 19 after adding a = 4 on 8 qubits."""
        # Arrange
        a = QuantumFloat(8)
        b = QuantumFloat(8)
        a[:] = 4
        b[:] = 15

        # Act
        with pytest.warns(QrispDeprecationWarning, match=QCLA_DEPRECATION):
            qcla(a, b)

        # Assert
        assert b.get_measurement() == {19: 1.0}

    def test_qcla_with_radix_exponent_zero_passes_adder_test_suite(self):
        """Edge case: the documented variant with radix exponent 0 passes inpl_adder_test."""

        # Arrange
        def qcla_2_0(x, y):
            return qcla(x, y, radix_base=2, radix_exponent=0)

        # Act / Assert
        with pytest.warns(QrispDeprecationWarning):
            inpl_adder_test(qcla_2_0)

    def test_calling_qcla_emits_deprecation_warning(self):
        """Variant: as documented, qcla is deprecated and announces its removal in Qrisp v0.12."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)

        # Act / Assert
        with pytest.warns(QrispDeprecationWarning, match="will be removed in Qrisp v0.12"):
            qcla(a, b)

    def test_qcla_wraps_around_on_overflow(self):
        """Variant: on 4 qubits 15 + 1 wraps around to 0 like the other adders."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)
        a[:] = 1
        b[:] = 15

        # Act
        with pytest.warns(QrispDeprecationWarning, match=QCLA_DEPRECATION):
            qcla(a, b)

        # Assert
        assert b.get_measurement() == {0: 1.0}

    @pytest.mark.xfail(
        reason=(
            "The qcla docstring documents an exception for adding a QuantumFloat of higher precision, but qcla "
            "adds the raw qubit values instead, so 0.5 + 2 silently yields 3."
        ),
        strict=True,
    )
    def test_qcla_rejects_summand_with_higher_precision(self):
        """Finding: as documented, adding 0.5 (exponent -1) onto an integer QuantumFloat raises an exception."""
        # Arrange
        a = QuantumFloat(3, -1)
        b = QuantumFloat(3)
        a[:] = 0.5
        b[:] = 2

        # Act / Assert
        with pytest.warns(QrispDeprecationWarning), pytest.raises(Exception, match="higher precision"):
            qcla(a, b)


class TestReqK0096RemaudAdderEqualSizes:
    """REQ-K-0096: qrisp.remaud_adder requires operands a and b of the same size N.

    Source: reference/Primitives/generated/qrisp.remaud_adder.rst
    """

    def test_operands_of_equal_size_are_added(self):
        """Normal case: as documented, with N = 4 for both operands, b = 5 becomes 9 and no carry is set."""
        # Arrange / Act
        result = _remaud(4, 5)

        # Assert
        assert result == {(4, 9, False): 1.0}

    def test_smaller_summand_is_rejected(self):
        """Edge case: a 3 qubit summand and a 4 qubit target violate the precondition and fail."""
        # Arrange
        a = QuantumFloat(3)
        b = QuantumFloat(4)
        carry = QuantumBool()

        # Act / Assert
        with pytest.raises(TypeError):
            remaud_adder(a, b, carry)

    def test_larger_summand_is_rejected(self):
        """Error case: a 5 qubit summand and a 4 qubit target violate the precondition and fail."""
        # Arrange
        a = QuantumFloat(5)
        b = QuantumFloat(4)
        carry = QuantumBool()

        # Act / Assert
        with pytest.raises(IndexError):
            remaud_adder(a, b, carry)

    def test_equal_sizes_in_superposition(self):
        """Variant: for all 16 values of a in superposition, b = 3 receives the correct sum and carry."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)
        carry = QuantumBool()
        h(a)
        b[:] = 3

        # Act
        remaud_adder(a, b, carry)

        # Assert
        outcomes = multi_measurement([a, b, carry])
        assert len(outcomes) == 16
        assert all((a_value + 3) % 16 == b_value for a_value, b_value, _ in outcomes)
        assert all((a_value + 3 >= 16) == carry_value for a_value, _, carry_value in outcomes)

    @pytest.mark.xfail(
        reason=(
            "remaud_adder only works from N = 4 on. For N = 1 it raises IndexError, for N = 2 and N = 3 a "
            "TypeError about negative integer powers, although the documentation names no minimum size."
        ),
        strict=True,
    )
    def test_operands_of_equal_size_three_are_added(self):
        """Finding: two operands of the same size N = 3 fulfil the precondition and are added."""
        # Arrange / Act
        result = _remaud(1, 2, size=3)

        # Assert
        assert result == {(1, 3, False): 1.0}

    @pytest.mark.xfail(
        reason="The docstring allows an int for a, but remaud_adder accesses a.size and raises AttributeError.",
        strict=True,
    )
    def test_classical_summand_is_added(self):
        """Finding: as documented, the summand a may be an integer."""
        # Arrange
        b = QuantumFloat(4)
        carry = QuantumBool()
        b[:] = 5

        # Act
        remaud_adder(4, b, carry)

        # Assert
        assert b.get_measurement() == {9: 1.0}


class TestReqK0097RemaudAdderCarry:
    """REQ-K-0097: qrisp.remaud_adder stores the overflow of the addition in the carry qubit z.

    Source: reference/Primitives/generated/qrisp.remaud_adder.rst
    """

    def test_overflow_is_stored_in_carry(self):
        """Normal case: 9 + 9 = 18 leaves 18 - 16 = 2 in b and sets the carry."""
        # Arrange / Act
        result = _remaud(9, 9)

        # Assert
        assert result == {(9, 2, True): 1.0}

    def test_smallest_overflow_sets_carry(self):
        """Edge case: 1 + 15 = 16 is the smallest sum that overflows, b becomes 0 and the carry is set."""
        # Arrange / Act
        result = _remaud(1, 15)

        # Assert
        assert result == {(1, 0, True): 1.0}

    def test_largest_sum_without_overflow_keeps_carry_clear(self):
        """Variant: 7 + 8 = 15 still fits into 4 qubits, so the carry stays clear."""
        # Arrange / Act
        result = _remaud(7, 8)

        # Assert
        assert result == {(7, 15, False): 1.0}

    def test_carry_can_be_a_quantum_float(self):
        """Variant: as in the documentation example, a one qubit QuantumFloat can hold the carry."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)
        carry = QuantumFloat(1)
        a[:] = 9
        b[:] = 9

        # Act
        remaud_adder(a, b, carry)

        # Assert
        assert carry.get_measurement() == {1: 1.0}

    @pytest.mark.xfail(
        reason="The docstring types the carry z as Qubit, but passing a single Qubit raises TypeError.",
        strict=True,
    )
    def test_carry_can_be_a_single_qubit(self):
        """Finding: as documented, the carry z may be a single Qubit."""
        # Arrange
        a = QuantumFloat(4)
        b = QuantumFloat(4)
        carry = QuantumBool()
        a[:] = 9
        b[:] = 9

        # Act
        remaud_adder(a, b, carry[0])

        # Assert
        assert carry.get_measurement() == {True: 1.0}


class TestReqK0089QuantumFloatMultiplication:
    """REQ-K-0089: The system multiplies two QuantumFloat objects.

    Source: reference/Primitives/generated/qrisp.hybrid_mult.rst
    """

    def test_multiplication_of_two_quantum_floats(self):
        """Normal case: 3 * 4 = 12, both with hybrid_mult and with the * operator."""
        # Arrange
        x, y = _factors(3, 4)

        # Act
        via_function = hybrid_mult(x, y)
        via_operator = x * y

        # Assert
        assert via_function.get_measurement() == {12: 1.0}
        assert via_operator.get_measurement() == {12: 1.0}

    def test_product_of_largest_factors_fits_into_result(self):
        """Edge case: the largest 3 qubit factors 7 * 7 = 49 fit, because the result gets 6 qubits."""
        # Arrange
        x, y = _factors(7, 7)

        # Act
        product = hybrid_mult(x, y)

        # Assert
        assert product.size == 6
        assert product.get_measurement() == {49: 1.0}

    def test_multiplication_in_superposition(self):
        """Variant: x in superposition of 0 to 3 times 3 yields the matching products 0, 3, 6 and 9."""
        # Arrange
        x = QuantumFloat(2)
        y = QuantumFloat(2)
        h(x)
        y[:] = 3

        # Act
        product = hybrid_mult(x, y)

        # Assert
        assert dict(multi_measurement([x, product])) == pytest.approx(
            {(0, 0): 0.25, (1, 3): 0.25, (2, 6): 0.25, (3, 9): 0.25}
        )

    def test_multiplication_of_signed_quantum_floats(self):
        """Variant: signed factors -3 * 2 yield -6."""
        # Arrange
        x, y = _factors(-3, 2, signed=True)

        # Act
        product = hybrid_mult(x, y)

        # Assert
        assert product.get_measurement() == {-6: 1.0}


class TestReqK0090ClassicalFactor:
    """REQ-K-0090: The multiplication of QuantumFloat objects supports optional classical factors.

    Source: reference/Primitives/generated/qrisp.hybrid_mult.rst
    """

    def test_classical_factor_scales_product(self):
        """Normal case: as documented, 3 * 4 with the classical factor 2 yields 24."""
        # Arrange
        x, y = _factors(3, 4)

        # Act
        product = hybrid_mult(x, y, cl_factor=2)

        # Assert
        assert product.get_measurement() == {24: 1.0}

    def test_classical_factor_zero(self):
        """Edge case: the classical factor 0 turns every product into 0."""
        # Arrange
        x, y = _factors(3, 2)

        # Act
        product = hybrid_mult(x, y, cl_factor=0)

        # Assert
        assert product.get_measurement() == {0: 1.0}

    def test_fractional_classical_factor(self):
        """Variant: the classical factor 0.5 halves the product 3 * 2 to 3."""
        # Arrange
        x, y = _factors(3, 2)

        # Act
        product = hybrid_mult(x, y, cl_factor=0.5)

        # Assert
        assert product.get_measurement() == {3: 1.0}

    def test_classical_factor_needs_no_extra_gates(self):
        """Variant: as documented, the factor 3 costs no extra gates compared to the factor 1."""

        # Arrange
        def compiled_gate_count(cl_factor):
            x, y = _factors(3, 2)
            product = hybrid_mult(x, y, cl_factor=cl_factor)
            return sum(product.qs.compile().count_ops().values())

        # Act
        with_factor, without_factor = compiled_gate_count(3), compiled_gate_count(1)

        # Assert
        assert with_factor <= without_factor

    @pytest.mark.xfail(
        reason=(
            "With unsigned factors the result type is unsigned regardless of the classical factor, so a negative "
            "factor silently wraps around: 3 * 2 * (-1) yields 58 instead of -6."
        ),
        strict=True,
    )
    def test_negative_classical_factor_yields_negative_product(self):
        """Finding: the classical factor -1 turns the product 3 * 2 into -6."""
        # Arrange
        x, y = _factors(3, 2)

        # Act
        product = hybrid_mult(x, y, cl_factor=-1)

        # Assert
        assert product.get_measurement() == {-6: 1.0}
