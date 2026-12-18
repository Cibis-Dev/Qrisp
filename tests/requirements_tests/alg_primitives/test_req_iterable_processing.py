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

"""Requirement-based tests for demultiplexing, cyclic shifting and permuting iterables (REQ-K-0121 to REQ-K-0123).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import (
    QuantumArray,
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    cyclic_shift,
    demux,
    h,
    multi_measurement,
    permute_iterable,
)


def _counting_array(size: int = 8) -> QuantumArray:
    """Return a QuantumArray that holds the values 0 to size - 1."""
    qa = QuantumArray(QuantumFloat(3), size)
    qa[:] = np.arange(size)
    return qa


def _outcomes_as_lists(qa: QuantumArray) -> dict[tuple, float]:
    """Return the measured distribution with plain tuples instead of OutcomeArrays as keys."""
    return {tuple(np.asarray(outcome).tolist()): probability for outcome, probability in qa.get_measurement().items()}


def _single_outcome(qa: QuantumArray) -> list:
    """Return the only measured outcome and fail if there is more than one."""
    outcomes = _outcomes_as_lists(qa)
    assert len(outcomes) == 1, f"expected exactly one outcome, got {outcomes}"
    return list(next(iter(outcomes)))


class TestReqK0121Demux:
    """REQ-K-0121: The system provides a demultiplexing function for quantum arguments.

    Source: reference/Primitives/index.rst
    """

    def test_input_is_moved_to_position_given_by_index(self):
        """Normal case: as documented, a set QuantumBool lands at position 0 or 2, depending on the index."""
        # Arrange
        signal = QuantumBool()
        signal.flip()
        index = QuantumFloat(2)
        h(index[1])

        # Act
        output = demux(signal, index)

        # Assert
        outcomes = {
            (index_value, tuple(np.asarray(array).tolist())): probability
            for (index_value, array), probability in multi_measurement([index, output]).items()
        }
        assert outcomes == pytest.approx({(0, (True, False, False, False)): 0.5, (2, (False, False, True, False)): 0.5})

    def test_input_is_moved_to_last_position(self):
        """Edge case: the index 3 moves the signal to the last of 4 positions."""
        # Arrange
        signal = QuantumBool()
        signal.flip()
        index = QuantumFloat(2)
        index[:] = 3

        # Act
        output = demux(signal, index)

        # Assert
        assert _single_outcome(output) == [False, False, False, True]

    def test_output_of_mismatching_size_raises(self):
        """Error case: as documented, 3 outputs do not match the 4 positions of a 2 qubit index."""
        # Arrange
        signal = QuantumBool()
        index = QuantumFloat(2)
        output = QuantumArray(qtype=QuantumBool(), shape=3)

        # Act / Assert
        with pytest.raises(Exception, match="Tried to demux with mismatching"):
            demux(signal, index, output)

    def test_qubit_is_moved_inside_quantum_variable(self):
        """Variant: as documented, the first qubit of '1000' is moved to position 2, giving '0010'."""
        # Arrange
        qv = QuantumVariable(4)
        qv[:] = "1000"
        index = QuantumFloat(2)
        index[:] = 2

        # Act
        demux(qv[0], index, qv)

        # Assert
        assert qv.get_measurement() == {"0010": 1.0}


class TestReqK0122CyclicShift:
    """REQ-K-0122: The system provides a shifting function for quantum arguments.

    Source: reference/Primitives/index.rst
    """

    def test_shift_by_two(self):
        """Normal case: as documented, shifting 0 to 7 by 2 yields [6, 7, 0, 1, 2, 3, 4, 5]."""
        # Arrange
        qa = _counting_array()

        # Act
        cyclic_shift(qa, shift_amount=2)

        # Assert
        assert _single_outcome(qa) == [6, 7, 0, 1, 2, 3, 4, 5]

    def test_shift_by_full_length_changes_nothing(self):
        """Edge case: shifting 8 entries by 8 positions leads back to the original order."""
        # Arrange
        qa = _counting_array()

        # Act
        cyclic_shift(qa, shift_amount=8)

        # Assert
        assert _single_outcome(qa) == list(range(8))

    def test_shift_by_quantum_amount(self):
        """Variant: as documented, a shift amount in superposition of 0, 1 and -3 yields three shifted arrays."""
        # Arrange
        qa = _counting_array()
        shift_amount = QuantumFloat(3, signed=True)
        shift_amount[:] = {0: 3**-0.5, 1: 3**-0.5, -3: 3**-0.5}

        # Act
        cyclic_shift(qa, shift_amount)

        # Assert
        assert _outcomes_as_lists(qa) == pytest.approx(
            {
                (0, 1, 2, 3, 4, 5, 6, 7): 1 / 3,
                (7, 0, 1, 2, 3, 4, 5, 6): 1 / 3,
                (3, 4, 5, 6, 7, 0, 1, 2): 1 / 3,
            },
            abs=1e-4,
        )

    def test_negative_shift_moves_in_opposite_direction(self):
        """Variant: the shift amount -1 moves every entry one position to the front."""
        # Arrange
        qa = _counting_array()

        # Act
        cyclic_shift(qa, shift_amount=-1)

        # Assert
        assert _single_outcome(qa) == [1, 2, 3, 4, 5, 6, 7, 0]


class TestReqK0123PermuteIterable:
    """REQ-K-0123: The system provides a permutation function for quantum arguments (permute_iterable).

    Source: reference/Primitives/index.rst
    """

    def test_documented_permutation(self):
        """Normal case: as documented, the permutation [1, 0, 3, 7, 5, 2, 6, 4] reorders 0 to 7 accordingly."""
        # Arrange
        qa = _counting_array()

        # Act
        permute_iterable(qa, perm=[1, 0, 3, 7, 5, 2, 6, 4])

        # Assert
        assert _single_outcome(qa) == [1, 0, 3, 7, 5, 2, 6, 4]

    def test_identity_permutation_changes_nothing(self):
        """Edge case: the identity permutation keeps the order 0 to 7."""
        # Arrange
        qa = _counting_array()

        # Act
        permute_iterable(qa, perm=list(range(8)))

        # Assert
        assert _single_outcome(qa) == list(range(8))

    def test_list_with_repeated_entries_raises(self):
        """Error case: a list containing 0 twice is no permutation and is rejected."""
        # Arrange
        qa = _counting_array()

        # Act / Assert
        with pytest.raises(ValueError, match="repeated elements"):
            permute_iterable(qa, perm=[0, 0, 1, 2, 3, 4, 5, 6])

    def test_permute_qubits_of_quantum_variable(self):
        """Variant: on the qubits of '100', the permutation [2, 0, 1] moves the set qubit to position 1."""
        # Arrange
        qv = QuantumVariable(3)
        qv[:] = "100"

        # Act
        permute_iterable(qv, perm=[2, 0, 1])

        # Assert
        assert qv.get_measurement() == {"010": 1.0}
