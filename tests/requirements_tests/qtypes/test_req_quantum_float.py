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

"""Requirement-based tests for QuantumFloat (REQ-K-0124 to REQ-K-0136).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import pytest
import sympy as sp

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, cx, h, multi_measurement, x
from qrisp.circuit import Qubit

QUANTUM_VARIABLE_DOCUMENTED_METHODS = (
    "delete",
    "get_measurement",
    "most_likely",
    "duplicate",
    "uncompute",
    "decoder",
    "encoder",
    "encode",
    "init_state",
    "init_from",
    "extend",
    "reduce",
    "app_phase_function",
    "custom",
)


def _measure_sign(qf: QuantumFloat):
    """Copy the sign qubit onto a QuantumBool and measure it, as in the documentation example of sign."""
    sign_copy = QuantumBool()
    cx(qf.sign(), sign_copy)
    return sign_copy.get_measurement()


def _symbols_by_qubit_index(poly: sp.Expr) -> list[sp.Symbol]:
    """Sort the symbols of a polynomial by the qubit index at the end of their names."""
    return sorted(poly.free_symbols, key=lambda symbol: int(symbol.name.rsplit("_", 1)[1]))


class TestReqK0124InheritsQuantumVariableMethods:
    """REQ-K-0124: QuantumFloat supports the methods of QuantumVariable.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_inherited_most_likely_returns_decoded_number(self):
        """Normal case: the inherited most_likely returns a number instead of a bitstring."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 3

        # Act
        value = qf.most_likely()

        # Assert
        assert isinstance(qf, QuantumVariable)
        assert value == 3

    def test_all_documented_quantum_variable_methods_are_available(self):
        """Edge case: every method listed on the QuantumVariable reference page can be called on a QuantumFloat."""
        # Arrange
        qf = QuantumFloat(2)

        # Act
        missing = [name for name in QUANTUM_VARIABLE_DOCUMENTED_METHODS if not callable(getattr(qf, name, None))]

        # Assert
        assert missing == []

    def test_inherited_delete_rejects_further_gates(self):
        """Error case: after the inherited delete, gates on the QuantumFloat are rejected."""
        # Arrange
        qf = QuantumFloat(2)
        qf.delete()

        # Act / Assert
        with pytest.raises(Exception, match="unallocated qubit"):
            x(qf[0])

    def test_inherited_uncompute_removes_arithmetic_result(self):
        """Variant: the sum a + b can be uncomputed while a and b keep their values."""
        # Arrange
        a = QuantumFloat(3)
        b = QuantumFloat(3)
        a[:] = 2
        b[:] = 3
        total = a + b

        # Act
        total.uncompute()

        # Assert
        assert total.is_deleted()
        assert a.get_measurement() == {2: 1.0}
        assert b.get_measurement() == {3: 1.0}


class TestReqK0125ExponentShift:
    """REQ-K-0125: QuantumFloat provides a method for shifting the exponent.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_exp_shift_multiplies_value_by_power_of_two(self):
        """Normal case: shifting the value 2 by 2 yields 8."""
        # Arrange
        qf = QuantumFloat(4)
        qf[:] = 2

        # Act
        qf.exp_shift(2)

        # Assert
        assert qf.get_measurement() == {8: 1.0}

    def test_negative_exp_shift_produces_fraction(self):
        """Edge case: shifting the value 1 by -3 yields 0.125 and a negative exponent."""
        # Arrange
        qf = QuantumFloat(4)
        qf[:] = 1

        # Act
        qf.exp_shift(-3)

        # Assert
        assert qf.exponent == -3
        assert qf.get_measurement() == {0.125: 1.0}

    def test_exp_shift_raises_for_non_integer_shift(self):
        """Error case: a fractional shift amount is rejected."""
        # Arrange
        qf = QuantumFloat(4)

        # Act / Assert
        with pytest.raises(TypeError, match="Tried to shift QuantumFloat exponent by non-integer value"):
            qf.exp_shift(1.5)

    def test_exp_shift_adds_no_quantum_gates(self):
        """Variant: the shift only changes the interpretation and adds nothing to the circuit."""
        # Arrange
        qf = QuantumFloat(4)
        qf[:] = 2
        instructions_before = len(qf.qs.data)

        # Act
        qf.exp_shift(2)

        # Assert
        assert len(qf.qs.data) == instructions_before


class TestReqK0126QuantumBitShift:
    """REQ-K-0126: QuantumFloat provides a method for a quantum mechanical bit shift.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_quantum_bit_shift_multiplies_value_by_power_of_two(self):
        """Normal case: shifting the value 1 by 2 on the quantum device yields 4."""
        # Arrange
        qf = QuantumFloat(4)
        qf[:] = 1

        # Act
        qf.quantum_bit_shift(2)

        # Assert
        assert qf.get_measurement() == {4: 1.0}

    def test_quantum_bit_shift_extends_register_to_avoid_overflow(self):
        """Edge case: shifting the largest 2 qubit value 3 by 1 allocates a qubit and yields 6."""
        # Arrange
        qf = QuantumFloat(2)
        qf[:] = 3

        # Act
        qf.quantum_bit_shift(1)

        # Assert
        assert qf.size > 2
        assert qf.get_measurement() == {6: 1.0}

    def test_quantum_bit_shift_raises_for_signed_float_with_quantum_amount(self):
        """Error case: a shift by a QuantumFloat amount is rejected for signed arguments."""
        # Arrange
        qf = QuantumFloat(2, signed=True)
        amount = QuantumFloat(2)

        # Act / Assert
        with pytest.raises(Exception, match="only supported for unsigned arguments"):
            qf.quantum_bit_shift(amount)

    def test_controlled_quantum_bit_shift_only_shifts_where_control_is_true(self):
        """Variant: inside a QuantumBool environment the shift is applied in superposition."""
        # Arrange
        qf = QuantumFloat(4)
        qf[:] = 1
        control_bool = QuantumBool()
        h(control_bool)

        # Act
        with control_bool:
            qf.quantum_bit_shift(2)

        # Assert
        assert dict(multi_measurement([qf, control_bool])) == pytest.approx({(1, False): 0.5, (4, True): 0.5})


class TestReqK0127SignificantQubit:
    """REQ-K-0127: QuantumFloat provides a method to access qubits by significance.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_significant_returns_qubit_of_given_power_of_two(self):
        """Normal case: flipping the qubit with significance -2 yields the value 0.25."""
        # Arrange
        qf = QuantumFloat(6, -3)

        # Act
        x(qf.significant(-2))

        # Assert
        assert qf.get_measurement() == {0.25: 1.0}

    def test_significant_at_lowest_and_highest_significance(self):
        """Edge case: the lowest and highest valid significance map to the first and last qubit."""
        # Arrange
        qf = QuantumFloat(6, -3)

        # Act
        lowest, highest = qf.significant(-3), qf.significant(2)

        # Assert
        assert lowest is qf[0]
        assert highest is qf[5]

    def test_significant_raises_outside_mantissa(self):
        """Error case: a significance just above the mantissa is rejected."""
        # Arrange
        qf = QuantumFloat(6, -3)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to retrieve invalid significant 3"):
            qf.significant(3)

    def test_significant_qubits_combine_to_sum_of_powers(self):
        """Variant: flipping the qubits with significance -2 and 2 yields 0.25 + 4 = 4.25."""
        # Arrange
        qf = QuantumFloat(6, -3)

        # Act
        x(qf.significant(-2))
        x(qf.significant(2))

        # Assert
        assert qf.get_measurement() == {4.25: 1.0}


class TestReqK0128SignQuery:
    """REQ-K-0128: QuantumFloat provides a method to query the sign.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_sign_reflects_probability_of_negative_values(self):
        """Normal case: two of three equally likely values are negative, so the sign is set with p=2/3."""
        # Arrange
        qf = QuantumFloat(4, signed=True)
        amplitude = 1 / 3**0.5
        qf[:] = {-1: amplitude, -2: amplitude, 1: amplitude}

        # Act
        sign = _measure_sign(qf)

        # Assert
        assert dict(sign) == pytest.approx({True: 2 / 3, False: 1 / 3}, abs=1e-4)

    def test_sign_of_zero_is_not_negative(self):
        """Edge case: zero is not negative, so the sign qubit stays in |0>."""
        # Arrange
        qf = QuantumFloat(4, signed=True)
        qf[:] = 0

        # Act
        sign = _measure_sign(qf)

        # Assert
        assert sign == {False: 1.0}

    def test_sign_raises_for_unsigned_float(self):
        """Error case: an unsigned QuantumFloat has no sign to query."""
        # Arrange
        qf = QuantumFloat(3)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to retrieve sign qubit of unsigned QuantumFloat"):
            qf.sign()

    def test_sign_of_negative_fraction_is_negative(self):
        """Variant: the negative fraction -0.25 sets the sign qubit."""
        # Arrange
        qf = QuantumFloat(3, -2, signed=True)
        qf[:] = -0.25

        # Act
        sign = _measure_sign(qf)

        # Assert
        assert sign == {True: 1.0}


class TestReqK0135SignReturnsSignQubit:
    """REQ-K-0135: The sign method of QuantumFloat returns the qubit representing the sign.

    Source: reference/Quantum Types/generated/qrisp.QuantumFloat.sign.rst
    """

    def test_sign_returns_last_qubit_of_register(self):
        """Normal case: the sign is held by the last qubit of a signed QuantumFloat."""
        # Arrange
        qf = QuantumFloat(3, signed=True)

        # Act
        sign_qubit = qf.sign()

        # Assert
        assert isinstance(sign_qubit, Qubit)
        assert sign_qubit is qf.reg[-1]

    def test_sign_of_smallest_signed_float(self):
        """Edge case: with a single mantissa qubit, the second of two qubits is the sign qubit."""
        # Arrange
        qf = QuantumFloat(1, signed=True)

        # Act
        sign_qubit = qf.sign()

        # Assert
        assert qf.size == 2
        assert sign_qubit is qf.reg[1]

    def test_x_gate_on_sign_qubit_does_not_negate_value(self):
        """Error case: flipping the sign qubit of 3 yields -5 (11 - 2**4), not -3, as warned in the docs."""
        # Arrange
        qf = QuantumFloat(3, signed=True)
        qf[:] = 3

        # Act
        x(qf.sign())

        # Assert
        assert qf.get_measurement() == {-5: 1.0}

    def test_sign_returns_qubit_added_by_add_sign(self):
        """Variant: after add_sign, the newly added qubit is returned as sign qubit."""
        # Arrange
        qf = QuantumFloat(3)
        original_qubits = list(qf.reg)
        qf.add_sign()

        # Act
        sign_qubit = qf.sign()

        # Assert
        assert sign_qubit not in original_qubits
        assert sign_qubit is qf.reg[-1]


class TestReqK0136SignRaisesForUnsigned:
    """REQ-K-0136: The sign method of QuantumFloat raises an exception for unsigned QuantumFloats.

    Source: reference/Quantum Types/generated/qrisp.QuantumFloat.sign.rst
    """

    def test_sign_of_unsigned_float_raises(self):
        """Normal case: an unsigned QuantumFloat raises a ValueError."""
        # Arrange
        qf = QuantumFloat(3)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to retrieve sign qubit of unsigned QuantumFloat"):
            qf.sign()

    def test_sign_of_single_qubit_unsigned_float_raises(self):
        """Edge case: an unsigned QuantumFloat with only one qubit raises as well."""
        # Arrange
        qf = QuantumFloat(1)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to retrieve sign qubit of unsigned QuantumFloat"):
            qf.sign()

    def test_sign_of_signed_float_does_not_raise(self):
        """Counter case: a signed QuantumFloat returns its sign qubit without an exception."""
        # Arrange
        qf = QuantumFloat(3, signed=True)

        # Act
        sign_qubit = qf.sign()

        # Assert
        assert sign_qubit is qf.reg[-1]

    def test_sign_of_unsigned_fractional_float_raises(self):
        """Variant: an unsigned QuantumFloat with negative exponent raises as well."""
        # Arrange
        qf = QuantumFloat(3, -2)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to retrieve sign qubit of unsigned QuantumFloat"):
            qf.sign()


class TestReqK0129AddSign:
    """REQ-K-0129: QuantumFloat provides a method to add a sign.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_add_sign_makes_float_signed(self):
        """Normal case: an unsigned QuantumFloat is signed afterwards."""
        # Arrange
        qf = QuantumFloat(4)
        signed_before = qf.signed

        # Act
        qf.add_sign()

        # Assert
        assert not signed_before
        assert qf.signed

    def test_add_sign_adds_exactly_one_qubit(self):
        """Edge case: exactly one qubit is added while the mantissa size stays the same."""
        # Arrange
        qf = QuantumFloat(4)
        size_before, msize_before = qf.size, qf.msize

        # Act
        qf.add_sign()

        # Assert
        assert qf.size == size_before + 1
        assert qf.msize == msize_before

    def test_add_sign_raises_for_signed_float(self):
        """Error case: a QuantumFloat that is already signed is rejected."""
        # Arrange
        qf = QuantumFloat(4, signed=True)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to add sign to signed QuantumFloat"):
            qf.add_sign()

    def test_add_sign_keeps_exponent_of_fractional_float(self):
        """Variant: a QuantumFloat with negative exponent keeps its exponent."""
        # Arrange
        qf = QuantumFloat(2, -1)

        # Act
        qf.add_sign()

        # Assert
        assert qf.signed
        assert qf.exponent == -1


class TestReqK0133AddSignConvertsToSigned:
    """REQ-K-0133: QuantumFloat.add_sign converts an unsigned QuantumFloat into its signed version.

    Source: reference/Quantum Types/generated/qrisp.QuantumFloat.add_sign.rst
    """

    def test_negative_value_can_be_encoded_after_add_sign(self):
        """Normal case: after add_sign the value -3 can be encoded."""
        # Arrange
        qf = QuantumFloat(3)
        qf.add_sign()

        # Act
        qf.encode(-3)

        # Assert
        assert qf.get_measurement() == {-3: 1.0}

    def test_value_range_after_add_sign(self):
        """Edge case: three mantissa qubits cover exactly -8 to 7 after add_sign."""
        # Arrange
        qf = QuantumFloat(3)
        qf.add_sign()

        # Act
        values = sorted(qf.decoder(i) for i in range(2**qf.size))

        # Assert
        assert values == list(range(-8, 8))

    def test_negative_value_cannot_be_encoded_without_add_sign(self):
        """Error case: without add_sign the unsigned QuantumFloat rejects -3."""
        # Arrange
        qf = QuantumFloat(3)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to encode negative number in an unsigned QuantumFloat"):
            qf.encode(-3)

    def test_add_sign_keeps_encoded_value(self):
        """Variant: a value encoded before add_sign is still measured afterwards."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 5

        # Act
        qf.add_sign()

        # Assert
        assert qf.get_measurement() == {5: 1.0}


class TestReqK0134AddSignRaisesForSigned:
    """REQ-K-0134: QuantumFloat.add_sign raises an exception if the QuantumFloat is already signed.

    Source: reference/Quantum Types/generated/qrisp.QuantumFloat.add_sign.rst
    """

    def test_add_sign_of_signed_float_raises(self):
        """Normal case: a QuantumFloat created as signed raises a ValueError."""
        # Arrange
        qf = QuantumFloat(3, signed=True)

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to add sign to signed QuantumFloat"):
            qf.add_sign()

    def test_second_add_sign_raises(self):
        """Edge case: the first call succeeds, the second one raises."""
        # Arrange
        qf = QuantumFloat(3)
        qf.add_sign()

        # Act / Assert
        with pytest.raises(ValueError, match="Tried to add sign to signed QuantumFloat"):
            qf.add_sign()

    def test_add_sign_of_unsigned_float_does_not_raise(self):
        """Counter case: an unsigned QuantumFloat is converted without an exception."""
        # Arrange
        qf = QuantumFloat(3)

        # Act
        qf.add_sign()

        # Assert
        assert qf.signed

    def test_failed_add_sign_leaves_float_unchanged(self):
        """Variant: after the rejected call the QuantumFloat keeps its size and sign."""
        # Arrange
        qf = QuantumFloat(3, signed=True)
        size_before = qf.size

        # Act
        with pytest.raises(ValueError):
            qf.add_sign()

        # Assert
        assert qf.size == size_before
        assert qf.signed


class TestReqK0130Truncate:
    """REQ-K-0130: QuantumFloat provides a method for truncation.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_truncate_returns_closest_representable_value(self):
        """Normal case: with precision 0.5, the value 0.5102341 is truncated to 0.5."""
        # Arrange
        qf = QuantumFloat(4, -1)

        # Act
        value = qf.truncate(0.5102341)

        # Assert
        assert value == 0.5

    def test_truncate_clips_to_unsigned_range(self):
        """Edge case: values above 7 or below 0 are clipped to the range of a 3 qubit unsigned QuantumFloat."""
        # Arrange
        qf = QuantumFloat(3)

        # Act
        above, below = qf.truncate(100), qf.truncate(-5)

        # Assert
        assert above == 7
        assert below == 0

    def test_truncate_rounds_to_nearest_instead_of_down(self):
        """Variant: 0.76 is closer to 1.0 than to 0.5 and is therefore rounded up."""
        # Arrange
        qf = QuantumFloat(3, -1)

        # Act
        value = qf.truncate(0.76)

        # Assert
        assert value == 1.0

    def test_truncate_clips_to_signed_minimum(self):
        """Variant: a signed QuantumFloat clips very small values to its minimum -8."""
        # Arrange
        qf = QuantumFloat(3, signed=True)

        # Act
        value = qf.truncate(-100)

        # Assert
        assert value == -8


class TestReqK0132ExpectationValue:
    """REQ-K-0132: QuantumFloat provides a method to calculate the expectation value.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_expectation_value_of_uniform_superposition(self):
        """Normal case: the uniform superposition of 0 to 15 has the expectation value 7.5."""
        # Arrange
        qf = QuantumFloat(4)
        h(qf)

        # Act
        expectation = qf.get_ev()

        # Assert
        assert expectation == pytest.approx(7.5)

    def test_expectation_value_of_deterministic_state(self):
        """Edge case: a QuantumFloat holding only 5 has the expectation value 5."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 5

        # Act
        expectation = qf.get_ev()

        # Assert
        assert expectation == pytest.approx(5)

    def test_expectation_value_of_deleted_float_raises(self):
        """Error case: a deleted QuantumFloat cannot be measured and has no expectation value."""
        # Arrange
        qf = QuantumFloat(2)
        qf.delete()

        # Act / Assert
        with pytest.raises(Exception, match="Tried to get measurement from deleted QuantumVariable"):
            qf.get_ev()

    def test_expectation_value_of_symmetric_signed_values(self):
        """Variant: -2 and 2 with equal probability cancel out to 0."""
        # Arrange
        qf = QuantumFloat(3, signed=True)
        qf[:] = {-2: 1, 2: 1}

        # Act
        expectation = qf.get_ev()

        # Assert
        assert expectation == pytest.approx(0)


class TestReqK0131SemiBooleanPolynomial:
    """REQ-K-0131: QuantumFloat provides a method for semi-boolean polynomials.

    Source: reference/Quantum Types/QuantumFloat.rst
    """

    def test_sb_poly_coefficients_of_signed_float(self):
        """Normal case: the documented example has the coefficients 0.5, 1, 2 and 28."""
        # Arrange
        qf = QuantumFloat(3, -1, signed=True, name="x")

        # Act
        coefficients = [float(c) for c in sp.Poly(qf.sb_poly(5)).coeffs()]

        # Assert
        assert coefficients == [0.5, 1.0, 2.0, 28.0]

    def test_sb_poly_of_single_qubit_float(self):
        """Edge case: a QuantumFloat with one qubit has a polynomial with one symbol and coefficient 1."""
        # Arrange
        qf = QuantumFloat(1)

        # Act
        poly = qf.sb_poly()

        # Assert
        assert len(poly.free_symbols) == 1
        assert [float(c) for c in sp.Poly(poly).coeffs()] == [1.0]

    def test_sb_poly_evaluates_to_decoded_value_for_every_outcome(self):
        """Variant: inserting the bits of each outcome into the polynomial yields the decoded value."""
        # Arrange
        qf = QuantumFloat(3, -1)
        poly = qf.sb_poly()
        symbols = _symbols_by_qubit_index(poly)

        # Act
        evaluated = [float(poly.subs({s: (i >> k) & 1 for k, s in enumerate(symbols)})) for i in range(2**qf.size)]

        # Assert
        assert evaluated == [qf.decoder(i) for i in range(2**qf.size)]

    def test_sb_poly_symbols_are_unique_per_float(self):
        """Variant: two QuantumFloats of the same shape use different symbols."""
        # Arrange
        first = QuantumFloat(3, -1)
        second = QuantumFloat(3, -1)

        # Act
        first_symbols, second_symbols = first.sb_poly().free_symbols, second.sb_poly().free_symbols

        # Assert
        assert first_symbols.isdisjoint(second_symbols)
