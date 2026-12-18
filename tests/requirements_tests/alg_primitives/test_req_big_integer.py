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

"""Requirement-based tests for the operator overloads of BigInteger (REQ-K-0066, REQ-K-0067, REQ-K-0068).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import jax
import pytest

from qrisp import BigInteger

LIMB_MAX = 2**32 - 1
X_128 = 2**100 + 123456789
Y_128 = 2**64 + 7
MODULUS_128 = 2**128


def _doc_pair():
    """Return the operands 42 and 100 of the documentation example, each made of two 32 bit integers."""
    return BigInteger.create(42, size=2), BigInteger.create(100, size=2)


class TestReqK0066BigIntegerArithmetic:
    """REQ-K-0066: The class BigInteger overloads the standard arithmetic operators.

    Source: reference/Jasp/Scalable Integer Type.rst
    """

    def test_documented_addition_and_subtraction(self):
        """Normal case: the documented example gives 42 + 100 = 142 and 100 - 42 = 58."""
        # Arrange
        a, b = _doc_pair()

        # Act
        total = (a + b)()
        difference = (b - a)()

        # Assert
        assert (total, difference) == (142, 58)

    def test_overflow_and_underflow_wrap_around_fixed_width(self):
        """Edge case: with one 32-bit limb, (2^32 - 1) + 1 wraps to 0 and 0 - 1 wraps to 2^32 - 1."""
        # Arrange
        largest = BigInteger.create(LIMB_MAX, size=1)
        one = BigInteger.create(1, size=1)
        zero = BigInteger.create(0, size=1)

        # Act
        overflow = (largest + one)()
        underflow = (zero - one)()

        # Assert
        assert (overflow, underflow) == (0, LIMB_MAX)

    def test_bigint_exponent_is_rejected(self):
        """Error case: the exponent of ** must be a plain integer, a BigInteger exponent raises TypeError."""
        # Arrange
        a, _ = _doc_pair()
        exponent = BigInteger.create(2, size=2)

        # Act / Assert
        with pytest.raises(TypeError, match="Unexpected input type"):
            a**exponent

    def test_128_bit_values_match_python_integers(self):
        """Variant: *, //, % and ** on 128-bit values agree with Python integers modulo 2^128."""
        # Arrange
        x = BigInteger.create_static(X_128, size=4)
        y = BigInteger.create_static(Y_128, size=4)

        # Act
        results = ((x * y)(), (x // y)(), (x % y)(), (y**2)())

        # Assert
        assert results == ((X_128 * Y_128) % MODULUS_128, X_128 // Y_128, X_128 % Y_128, Y_128**2 % MODULUS_128)

    def test_addition_works_inside_jax_jit(self):
        """Variant: the operators are JAX compatible, so 42 + 100 also gives 142 inside jax.jit."""
        # Arrange
        a, b = _doc_pair()
        jitted_add = jax.jit(lambda x, y: x + y)

        # Act
        total = jitted_add(a, b)()

        # Assert
        assert total == 142


class TestReqK0067BigIntegerBitwise:
    """REQ-K-0067: The class BigInteger overloads the bitwise operators.

    Source: reference/Jasp/Scalable Integer Type.rst
    """

    def test_and_or_xor_match_python(self):
        """Normal case: 12 & 10, 12 | 10 and 12 ^ 10 give 8, 14 and 6 like Python integers."""
        # Arrange
        a = BigInteger.create(0b1100, size=1)
        b = BigInteger.create(0b1010, size=1)

        # Act
        results = ((a & b)(), (a | b)(), (a ^ b)())

        # Assert
        assert results == (8, 14, 6)

    def test_invert_flips_all_bits_of_fixed_width(self):
        """Edge case: ~0 on one 32-bit limb gives 2^32 - 1, because all 32 bits are flipped."""
        # Arrange
        zero = BigInteger.create(0, size=1)

        # Act
        inverted = (~zero)()

        # Assert
        assert inverted == LIMB_MAX

    def test_shifts_cross_limbs_and_drop_bits_beyond_width(self):
        """Variant: the documented 42 << 2 = 168 holds, 1 << 40 reaches the second limb, 1 << 64 is cut off."""
        # Arrange
        a, b = _doc_pair()
        one = BigInteger.create(1, size=2)

        # Act
        results = ((a << 2)(), (b >> 3)(), (one << 40)(), (one << 64)())

        # Assert
        assert results == (168, 12, 2**40, 0)

    def test_128_bit_bitwise_operators_match_python(self):
        """Variant: &, |, ^ and ~ on 128-bit values agree with Python integers."""
        # Arrange
        x = BigInteger.create_static(X_128, size=4)
        y = BigInteger.create_static(Y_128, size=4)

        # Act
        results = ((x & y)(), (x | y)(), (x ^ y)(), (~x)())

        # Assert
        assert results == (X_128 & Y_128, X_128 | Y_128, X_128 ^ Y_128, MODULUS_128 - 1 - X_128)


class TestReqK0068BigIntegerComparison:
    """REQ-K-0068: The class BigInteger overloads the comparison operators.

    Source: reference/Jasp/Scalable Integer Type.rst
    """

    def test_all_comparisons_for_42_and_100(self):
        """Normal case: the six comparison operators on 42 and 100 give the same answers as Python."""
        # Arrange
        a, b = _doc_pair()

        # Act
        results = [bool(op) for op in (a < b, a <= b, a > b, a >= b, a == b, a != b)]

        # Assert
        assert results == [True, True, False, False, False, True]

    def test_equal_values(self):
        """Edge case: for two equal values only ==, <= and >= are true."""
        # Arrange
        a = BigInteger.create(42, size=2)
        b = BigInteger.create(42, size=2)

        # Act
        results = [bool(op) for op in (a < b, a <= b, a > b, a >= b, a == b, a != b)]

        # Assert
        assert results == [False, True, False, True, True, False]

    def test_different_limb_counts_are_rejected(self):
        """Error case: operands with different numbers of limbs cannot be compared and raise AssertionError."""
        # Arrange
        short = BigInteger.create(1, size=1)
        long = BigInteger.create(1, size=2)

        # Act / Assert
        with pytest.raises(AssertionError):
            short < long

    def test_high_limb_decides_over_full_low_limbs(self):
        """Variant: 2^96 is greater than 2^96 - 1, although the smaller number has all lower limbs full."""
        # Arrange
        high = BigInteger.create_static(2**96, size=4)
        low = BigInteger.create_static(2**96 - 1, size=4)

        # Act
        results = (bool(high > low), bool(high < low), bool(high == low))

        # Assert
        assert results == (True, False, False)
