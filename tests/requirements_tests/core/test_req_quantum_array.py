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

"""Requirement-based tests for QuantumArray (REQ-K-0022 to REQ-K-0182).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import QuantumArray, QuantumBool, QuantumChar, QuantumFloat, QuantumModulus


def _encoded_array(values, qtype) -> QuantumArray:
    values = np.array(values)
    qa = QuantumArray(qtype, shape=values.shape)
    qa[:] = values
    return qa


def _deterministic_outcome(qa: QuantumArray) -> np.ndarray:
    """Return the only measured outcome as a NumPy array and fail if there is more than one."""
    result = qa.get_measurement()
    assert len(result) == 1, f"expected exactly one outcome, got {dict(result)}"
    return np.asarray(next(iter(result)))


class TestReqK0022Slicing:
    """REQ-K-0022: The system provides slicing for QuantumArray.

    Source: reference/index.rst
    """

    def test_slice_returns_sub_array_with_selected_values(self):
        """Normal case: the slice [1:3] of [0, 1, 2, 3] is a QuantumArray holding [1, 2]."""
        # Arrange
        qa = _encoded_array([0, 1, 2, 3], QuantumFloat(3))

        # Act
        sliced = qa[1:3]

        # Assert
        assert isinstance(sliced, QuantumArray)
        np.testing.assert_array_equal(_deterministic_outcome(sliced), [1, 2])

    def test_integer_index_returns_last_entry_as_quantum_variable(self):
        """Edge case: the index 3 and the index -1 both return the last entry as a QuantumFloat."""
        # Arrange
        qa = _encoded_array([0, 1, 2, 3], QuantumFloat(3))

        # Act
        last, last_from_end = qa[3], qa[-1]

        # Assert
        assert isinstance(last, QuantumFloat)
        assert last is last_from_end
        assert last.get_measurement() == {3: 1.0}

    def test_index_beyond_last_entry_raises(self):
        """Error case: the index 4 does not exist in an array with four entries."""
        # Arrange
        qa = QuantumArray(QuantumFloat(3), shape=4)

        # Act / Assert
        with pytest.raises(Exception, match="out of bounds"):
            qa[4]

    def test_slice_is_view_on_original_qubits(self):
        """Variant: writing into a slice changes the original array and allocates no qubits."""
        # Arrange
        qa = QuantumArray(QuantumFloat(3), shape=4)
        qubits_before = len(qa.qs.qubits)

        # Act
        qa[1:3][:] = np.array([5, 6])

        # Assert
        assert len(qa.qs.qubits) == qubits_before
        np.testing.assert_array_equal(_deterministic_outcome(qa), [0, 5, 6, 0])

    @pytest.mark.xfail(
        reason=(
            "jax clamps out-of-bounds indices and QuantumArray only checks bounds for fully indexed entries, "
            "so a row index beyond the first axis silently returns the last row instead of raising like numpy."
        ),
        strict=True,
    )
    def test_row_index_beyond_first_axis_raises(self):
        """Finding: like numpy, the row index 5 of a 2x2 array is rejected."""
        # Arrange
        qa = QuantumArray(QuantumFloat(2), shape=(2, 2))

        # Act / Assert
        with pytest.raises(Exception, match="out of bounds"):
            qa[5]


class TestReqK0023Reshape:
    """REQ-K-0023: The system provides reshaping for QuantumArray.

    Source: reference/index.rst
    """

    def test_reshape_into_three_dimensions(self):
        """Normal case: the values 0 to 7 are reshaped into a 2x2x2 array as in the documentation."""
        # Arrange
        qa = _encoded_array(np.arange(8), QuantumFloat(3))

        # Act
        reshaped = qa.reshape((2, 2, 2))

        # Assert
        assert reshaped.shape == (2, 2, 2)
        np.testing.assert_array_equal(_deterministic_outcome(reshaped), [[[0, 1], [2, 3]], [[4, 5], [6, 7]]])

    def test_reshape_infers_dimension_given_as_minus_one(self):
        """Edge case: as in numpy, -1 lets the reshape infer the missing dimension."""
        # Arrange
        qa = QuantumArray(QuantumFloat(3), shape=8)

        # Act
        reshaped = qa.reshape(4, -1)

        # Assert
        assert reshaped.shape == (4, 2)

    def test_reshape_to_incompatible_size_raises(self):
        """Error case: 8 entries cannot be reshaped into a 3x3 array."""
        # Arrange
        qa = QuantumArray(QuantumFloat(3), shape=8)

        # Act / Assert
        with pytest.raises(TypeError, match="cannot reshape array"):
            qa.reshape(3, 3)

    def test_reshape_is_view_on_original_entries(self):
        """Variant: the reshaped array reuses the entries of the original and allocates no qubits."""
        # Arrange
        qa = QuantumArray(QuantumFloat(3), shape=8)
        qubits_before = len(qa.qs.qubits)

        # Act
        reshaped = qa.reshape((2, 2, 2))

        # Assert
        assert reshaped[1, 1, 1] is qa[7]
        assert len(reshaped.qs.qubits) == qubits_before


class TestReqK0024Transpose:
    """REQ-K-0024: The system provides transposing for QuantumArray.

    Source: reference/index.rst
    """

    def test_transpose_swaps_rows_and_columns(self):
        """Normal case: the 2x3 array [[0, 1, 2], [3, 4, 5]] becomes the 3x2 array [[0, 3], [1, 4], [2, 5]]."""
        # Arrange
        qa = _encoded_array([[0, 1, 2], [3, 4, 5]], QuantumFloat(3))

        # Act
        transposed = qa.transpose()

        # Assert
        assert transposed.shape == (3, 2)
        np.testing.assert_array_equal(_deterministic_outcome(transposed), [[0, 3], [1, 4], [2, 5]])

    def test_transpose_of_one_dimensional_array_is_unchanged(self):
        """Edge case: as in numpy, a one dimensional array keeps its shape and order."""
        # Arrange
        qa = _encoded_array([1, 2, 3], QuantumFloat(3))

        # Act
        transposed = qa.transpose()

        # Assert
        assert transposed.shape == (3,)
        np.testing.assert_array_equal(_deterministic_outcome(transposed), [1, 2, 3])

    def test_transpose_with_axis_out_of_range_raises(self):
        """Error case: a two dimensional array has no axis 2."""
        # Arrange
        qa = QuantumArray(QuantumFloat(3), shape=(2, 3))

        # Act / Assert
        with pytest.raises(ValueError, match="out of bounds"):
            qa.transpose(0, 2)

    def test_transpose_with_explicit_axes_permutes_entries(self):
        """Variant: transpose(1, 0, 2) on a 2x3x4 array swaps the first two axes without copying entries."""
        # Arrange
        qa = QuantumArray(QuantumFloat(1), shape=(2, 3, 4))

        # Act
        transposed = qa.transpose(1, 0, 2)

        # Assert
        assert transposed.shape == (3, 2, 4)
        assert transposed[2, 1, 3] is qa[1, 2, 3]


class TestReqK0025Concatenate:
    """REQ-K-0025: The system provides concatenation for QuantumArray.

    Source: reference/index.rst
    """

    def test_concatenate_appends_second_array(self):
        """Normal case: [0, 1] and [2, 3] are concatenated to [0, 1, 2, 3]."""
        # Arrange
        first = _encoded_array([0, 1], QuantumFloat(3))
        second = _encoded_array([2, 3], QuantumFloat(3))

        # Act
        combined = first.concatenate(second)

        # Assert
        assert combined.shape == (4,)
        np.testing.assert_array_equal(_deterministic_outcome(combined), [0, 1, 2, 3])

    def test_concatenate_along_second_axis(self):
        """Edge case: a 2x1 and a 2x2 array are joined column wise into a 2x3 array."""
        # Arrange
        left = _encoded_array([[1], [4]], QuantumFloat(3))
        right = _encoded_array([[2, 3], [5, 6]], QuantumFloat(3))

        # Act
        combined = left.concatenate(right, axis=1)

        # Assert
        assert combined.shape == (2, 3)
        np.testing.assert_array_equal(_deterministic_outcome(combined), [[1, 2, 3], [4, 5, 6]])

    def test_concatenate_with_different_qtype_raises(self):
        """Error case: arrays of QuantumFloats with 3 and 2 qubits cannot be concatenated."""
        # Arrange
        first = QuantumArray(QuantumFloat(3), shape=2)
        second = QuantumArray(QuantumFloat(2), shape=2)

        # Act / Assert
        with pytest.raises(Exception, match="Tried to concatenate two QuantumArrays with non-identical qtype"):
            first.concatenate(second)

    def test_concatenate_is_view_on_original_entries(self):
        """Variant: the result reuses the entries of both arrays and allocates no qubits."""
        # Arrange
        first = QuantumArray(QuantumFloat(3), shape=2)
        second = QuantumArray(QuantumFloat(3), shape=2)
        qubits_before = len(first.qs.qubits) + len(second.qs.qubits)

        # Act
        combined = first.concatenate(second)

        # Assert
        assert combined[0] is first[0]
        assert combined[2] is second[0]
        assert len(combined.qs.qubits) == qubits_before


class TestReqK0179Addition:
    """REQ-K-0179: The system provides addition for QuantumArray.

    Source: reference/Core/QuantumArray.rst
    """

    def test_element_wise_addition_of_two_arrays(self):
        """Normal case: the identity matrix plus itself yields [[2, 0], [0, 2]]."""
        # Arrange
        a = _encoded_array(np.eye(2), QuantumFloat(2))
        b = _encoded_array(np.eye(2), QuantumFloat(2))

        # Act
        result = a + b

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [[2, 0], [0, 2]])

    def test_scalar_addition_overflows_within_qtype(self):
        """Edge case: with a classical scalar the result keeps the 2 qubit type, so 3 + 1 wraps around to 0."""
        # Arrange
        qa = _encoded_array([3, 0], QuantumFloat(2))

        # Act
        result = qa + 1

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [0, 1])

    def test_addition_with_different_shape_raises(self):
        """Error case: arrays of length 2 and 3 cannot be added element-wise."""
        # Arrange
        a = QuantumArray(QuantumFloat(2), shape=2)
        b = QuantumArray(QuantumFloat(2), shape=3)

        # Act / Assert
        with pytest.raises(ValueError, match="Shape mismatch"):
            a + b

    def test_quantum_addition_enlarges_result_to_avoid_overflow(self):
        """Variant: two quantum arrays yield a larger result type, so 3 + 3 gives 6 without overflow."""
        # Arrange
        a = _encoded_array([3, 3], QuantumFloat(2))
        b = _encoded_array([3, 1], QuantumFloat(2))

        # Act
        result = a + b

        # Assert
        assert result.qtype.size > a.qtype.size
        np.testing.assert_array_equal(_deterministic_outcome(result), [6, 4])


class TestReqK0180Subtraction:
    """REQ-K-0180: The system provides subtraction for QuantumArray.

    Source: reference/Core/QuantumArray.rst
    """

    def test_element_wise_subtraction_of_two_arrays(self):
        """Normal case: [3, 2] minus [1, 2] yields [2, 0]."""
        # Arrange
        a = _encoded_array([3, 2], QuantumFloat(2))
        b = _encoded_array([1, 2], QuantumFloat(2))

        # Act
        result = a - b

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [2, 0])

    def test_scalar_subtraction_overflows_within_qtype(self):
        """Edge case: as documented, the identity minus 2 wraps around to [[3, 2], [2, 3]] instead of negatives."""
        # Arrange
        qa = _encoded_array(np.eye(2), QuantumFloat(2))

        # Act
        result = qa - 2

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [[3, 2], [2, 3]])

    def test_subtraction_of_numpy_array_with_different_shape_raises(self):
        """Error case: a 2x2 array and a numpy array of length 3 cannot be subtracted element-wise."""
        # Arrange
        qa = QuantumArray(QuantumFloat(2), shape=(2, 2))

        # Act / Assert
        with pytest.raises(ValueError, match="Shape mismatch"):
            qa - np.ones(3)

    def test_quantum_subtraction_supports_negative_results(self):
        """Variant: two quantum arrays yield a signed result type, so 0 - 1 gives -1."""
        # Arrange
        a = _encoded_array([0, 1], QuantumFloat(2))
        b = _encoded_array([1, 1], QuantumFloat(2))

        # Act
        result = a - b

        # Assert
        assert result.qtype.signed
        np.testing.assert_array_equal(_deterministic_outcome(result), [-1, 0])


class TestReqK0181Multiplication:
    """REQ-K-0181: The system provides multiplication for QuantumArray.

    Source: reference/Core/QuantumArray.rst
    """

    def test_element_wise_multiplication_of_two_arrays(self):
        """Normal case: the identity matrix times itself yields the identity matrix."""
        # Arrange
        a = _encoded_array(np.eye(2), QuantumFloat(2))
        b = _encoded_array(np.eye(2), QuantumFloat(2))

        # Act
        result = a * b

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [[1, 0], [0, 1]])

    def test_multiplication_of_largest_values_does_not_overflow(self):
        """Edge case: the largest 2 qubit value 3 times 3 gives 9 because the result type is enlarged."""
        # Arrange
        a = _encoded_array([3, 2], QuantumFloat(2))
        b = _encoded_array([3, 3], QuantumFloat(2))

        # Act
        result = a * b

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [9, 6])

    def test_float_array_times_classical_scalar_raises(self):
        """Error case: as documented, a QuantumFloat array cannot be multiplied by a classical scalar."""
        # Arrange
        qa = _encoded_array([1, 2], QuantumFloat(2))

        # Act / Assert
        with pytest.raises(NotImplementedError, match="Quantum-classical multiplication is not supported"):
            qa * 2

    def test_modulus_array_times_classical_scalar(self):
        """Variant: a QuantumModulus array may be multiplied by a scalar, so [2, 3] * 3 gives [6, 2] modulo 7."""
        # Arrange
        qa = _encoded_array([2, 3], QuantumModulus(7))

        # Act
        result = qa * 3

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [6, 2])


class TestReqK0182Comparison:
    """REQ-K-0182: The system provides comparison operators for QuantumArray.

    Source: reference/Core/QuantumArray.rst
    """

    def test_element_wise_equality_returns_quantum_bool_array(self):
        """Normal case: comparing [[0, 1], [2, 3]] with [[0, 3], [2, 1]] yields [[True, False], [True, False]]."""
        # Arrange
        a = _encoded_array([[0, 1], [2, 3]], QuantumFloat(2))
        b = _encoded_array([[0, 3], [2, 1]], QuantumFloat(2))

        # Act
        result = a == b

        # Assert
        assert isinstance(result.qtype, QuantumBool)
        np.testing.assert_array_equal(_deterministic_outcome(result), [[True, False], [True, False]])

    def test_strict_comparisons_are_false_for_equal_entries(self):
        """Edge case: where both arrays hold the same value, neither < nor > is true."""
        # Arrange
        a = _encoded_array([[0, 1], [2, 3]], QuantumFloat(2))
        b = _encoded_array([[0, 3], [2, 1]], QuantumFloat(2))

        # Act
        less, greater = a < b, a > b

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(less), [[False, True], [False, False]])
        np.testing.assert_array_equal(_deterministic_outcome(greater), [[False, False], [False, True]])

    def test_comparison_of_char_arrays_raises(self):
        """Error case: comparison operators require QuantumFloat arrays, QuantumChar arrays are rejected."""
        # Arrange
        a = QuantumArray(QuantumChar(), shape=2)
        b = QuantumArray(QuantumChar(), shape=2)

        # Act / Assert
        with pytest.raises(TypeError, match="Element-wise operations require qtype 'QuantumFloat'"):
            a == b

    def test_comparison_with_classical_scalar(self):
        """Variant: [0, 1, 2, 3] > 1 yields [False, False, True, True]."""
        # Arrange
        qa = _encoded_array([0, 1, 2, 3], QuantumFloat(2))

        # Act
        result = qa > 1

        # Assert
        np.testing.assert_array_equal(_deterministic_outcome(result), [False, False, True, True])
