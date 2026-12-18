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

"""Requirement-based tests for ported Jasp features, QuantumFloat arithmetic and dynamic mcx (REQ-K-0153, 0154).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/.
"""

import pytest

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, h, mcx, measure, x
from qrisp.jasp import jaspify, terminal_sampling


def _prepared(value, size=4):
    qf = QuantumFloat(size)
    qf[:] = value
    return qf


def _all_controls_set(n):
    """Apply mcx with n controls that are all 1 and return the measured target, which must be True."""
    controls = QuantumVariable(n)
    target = QuantumBool()
    x(controls)
    mcx(controls, target)
    return measure(target)


class TestReqK0153JaspQuantumFloatArithmetic:
    """REQ-K-0153: The system supports arithmetic and comparisons with unsigned integer QuantumFloats in Jasp mode.

    Source: reference/Jasp/Ported Features.rst
    """

    def test_arithmetic_and_comparisons_of_3_and_5(self):
        """Normal case: in Jasp mode 3 and 5 give sum 8, product 15, difference 2, 3 < 5 true and 3 == 5 false."""

        # Arrange
        @jaspify
        def main():
            a = _prepared(3)
            b = _prepared(5)
            return measure(a + b), measure(a * b), measure(b - a), measure(a < b), measure(a == b)

        # Act
        results = main()

        # Assert
        assert [int(value) for value in results] == [8, 15, 2, 1, 0]

    def test_product_of_largest_4_bit_values(self):
        """Edge case: 15 * 15 gives 225, so the product register grows beyond the 4 input qubits."""

        # Arrange
        @jaspify
        def main():
            return measure(_prepared(15) * _prepared(15))

        # Act
        product = main()

        # Assert
        assert int(product) == 225

    def test_comparison_on_superposition(self):
        """Variant: for a in uniform superposition over 0 to 3, a < 2 is true exactly for 0 and 1."""

        # Arrange
        @terminal_sampling
        def main():
            a = QuantumFloat(2)
            h(a)
            return a, a < 2

        # Act
        result = main()

        # Assert
        assert result == {(0.0, True): 0.25, (1.0, True): 0.25, (2.0, False): 0.25, (3.0, False): 0.25}

    def test_in_place_addition_and_subtraction(self):
        """Variant: a = 3, then a += 5 and a -= 1 gives 7."""

        # Arrange
        @jaspify
        def main():
            a = _prepared(3)
            b = _prepared(5)
            a += b
            a -= 1
            return measure(a)

        # Act
        value = main()

        # Assert
        assert int(value) == 7

    @pytest.mark.xfail(
        reason=(
            "In Jasp mode QuantumFloat.__add__ copies self and adds in place, so the result keeps "
            "the 4 qubits of self and 15 + 15 overflows to 14; static mode returns 30."
        ),
        strict=True,
    )
    def test_sum_has_same_size_as_in_static_mode(self):
        """Finding: 15 + 15 should give 30 as in static mode, but Jasp mode wraps the sum to 14."""

        # Arrange
        @jaspify
        def main():
            return measure(_prepared(15) + _prepared(15))

        # Act
        total = main()

        # Assert
        assert int(total) == 30


class TestReqK0154DynamicMcx:
    """REQ-K-0154: The system supports mcx with a dynamic number of control qubits.

    Source: reference/Jasp/Ported Features.rst
    """

    def test_flips_target_for_several_control_counts(self):
        """Normal case: one jaspified function flips the target for 1, 2, 3 and 5 controls given at runtime."""
        # Arrange
        main = jaspify(_all_controls_set)

        # Act
        results = [bool(main(n)) for n in (1, 2, 3, 5)]

        # Assert
        assert results == [True, True, True, True]

    def test_one_control_off_keeps_target(self):
        """Edge case: with 4 controls of which the last is 0, the target is not flipped."""

        # Arrange
        @jaspify
        def main(n):
            controls = QuantumVariable(n)
            target = QuantumBool()
            x(controls[: n - 1])
            mcx(controls, target)
            return measure(target)

        # Act
        flipped = main(4)

        # Assert
        assert not bool(flipped)

    def test_superposition_flips_only_all_ones(self):
        """Variant: for 2 controls in uniform superposition only the value 3 flips the target."""

        # Arrange
        @terminal_sampling
        def main(n):
            controls = QuantumFloat(n)
            target = QuantumBool()
            h(controls)
            mcx(controls, target)
            return controls, target

        # Act
        result = main(2)

        # Assert
        assert result == {(0.0, False): 0.25, (1.0, False): 0.25, (2.0, False): 0.25, (3.0, True): 0.25}

    def test_control_state_zero(self):
        """Variant: with ctrl_state=0 the target flips when all 3 controls are 0."""

        # Arrange
        @jaspify
        def main(n):
            controls = QuantumVariable(n)
            target = QuantumBool()
            mcx(controls, target, ctrl_state=0)
            return measure(target)

        # Act
        flipped = main(3)

        # Assert
        assert bool(flipped)
