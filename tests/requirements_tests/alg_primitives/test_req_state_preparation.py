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

"""Requirement-based tests for state, Dicke state and unbalanced W state preparation (REQ-K-0114 to REQ-K-0116).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import QuantumFloat, QuantumVariable, dicke_state, prepare, unbalanced_w_state, x

DOCUMENTED_TARGET = np.array([0, 1, 2, 3], dtype=float)


def _real_amplitudes(qf: QuantumFloat) -> list[float]:
    """Return the real parts of the amplitudes, ordered by the encoded value."""
    amplitude = qf.qs.statevector("function")
    return [float(np.real(amplitude({qf: i}))) for i in range(2**qf.size)]


def _dicke(size, hamming_weight, **kwargs):
    """Set the last hamming_weight qubits to 1, as dicke_state requires, and prepare the Dicke state."""
    qv = QuantumVariable(size)
    for i in range(size - hamming_weight, size):
        x(qv[i])
    dicke_state(qv, hamming_weight, **kwargs)
    return qv


class TestReqK0114StatePreparation:
    """REQ-K-0114: The system provides an implementation for quantum state preparation.

    Source: reference/Primitives/index.rst
    """

    def test_prepare_documented_target_vector(self):
        """Normal case: as documented, the normalized vector (0, 1, 2, 3)/sqrt(14) becomes the amplitudes."""
        # Arrange
        target = DOCUMENTED_TARGET / np.linalg.norm(DOCUMENTED_TARGET)
        qf = QuantumFloat(2)

        # Act
        prepare(qf, target)

        # Assert
        assert _real_amplitudes(qf) == pytest.approx(target, abs=1e-6)

    def test_unnormalized_target_is_normalized(self):
        """Edge case: as documented, the unnormalized vector (0, 1, 2, 3) is normalized automatically."""
        # Arrange
        qf = QuantumFloat(2)

        # Act
        prepare(qf, DOCUMENTED_TARGET)

        # Assert
        assert _real_amplitudes(qf) == pytest.approx(DOCUMENTED_TARGET / np.sqrt(14), abs=1e-6)

    def test_target_of_wrong_length_raises(self):
        """Error case: as documented, 2 qubits need exactly 4 amplitudes, 3 are rejected."""
        # Arrange
        qf = QuantumFloat(2)

        # Act / Assert
        with pytest.raises(ValueError, match="Statevector length must be 4 for 2 qubits"):
            prepare(qf, np.array([1.0, 2.0, 3.0]))

    def test_reversed_uses_big_endian_order(self):
        """Variant: with reversed=True the amplitudes of the indices 1 and 2 swap places."""
        # Arrange
        target = DOCUMENTED_TARGET / np.linalg.norm(DOCUMENTED_TARGET)
        qf = QuantumFloat(2)

        # Act
        prepare(qf, target, reversed=True)

        # Assert
        assert _real_amplitudes(qf) == pytest.approx(target[[0, 2, 1, 3]], abs=1e-6)


class TestReqK0115DickeState:
    """REQ-K-0115: The system provides an implementation for Dicke state preparation.

    Source: reference/Primitives/index.rst
    """

    def test_dicke_state_of_weight_two_on_four_qubits(self):
        """Normal case: as documented, from '0011' all 6 states with two ones appear with probability 1/6."""
        # Arrange / Act
        qv = _dicke(4, 2)

        # Assert
        result = qv.get_measurement()
        assert len(result) == 6
        assert all(label.count("1") == 2 for label in result)
        assert dict(result) == pytest.approx({label: 1 / 6 for label in result})

    def test_dicke_state_of_weight_zero(self):
        """Edge case: the only state with no ones on 3 qubits is '000'."""
        # Arrange / Act
        qv = _dicke(3, 0)

        # Assert
        assert qv.get_measurement() == {"000": 1.0}

    def test_weight_larger_than_qubit_count_raises(self):
        """Error case: as documented, 4 ones do not fit on 3 qubits."""
        # Arrange
        qv = QuantumVariable(3)

        # Act / Assert
        with pytest.raises(ValueError, match="must satisfy 0 <= k <= n"):
            dicke_state(qv, 4)

    def test_divide_and_conquer_gives_same_state(self):
        """Variant: the documented method divide-and-conquer prepares the same distribution."""
        # Arrange / Act
        qv = _dicke(4, 2, method="divide-and-conquer")

        # Assert
        result = qv.get_measurement()
        assert len(result) == 6
        assert dict(result) == pytest.approx({label: 1 / 6 for label in result})


class TestReqK0116UnbalancedWState:
    """REQ-K-0116: The system provides an implementation for unbalanced W state preparation.

    Source: reference/Primitives/index.rst
    """

    def test_documented_amplitudes(self):
        """Normal case: as documented, (1j, 2, 3, 4) yields the probabilities 1/30, 4/30, 9/30 and 16/30."""
        # Arrange
        qv = QuantumVariable(4)

        # Act
        unbalanced_w_state(qv, np.array([1j, 2, 3, 4]))

        # Assert
        assert dict(qv.get_measurement()) == pytest.approx(
            {"1000": 1 / 30, "0100": 4 / 30, "0010": 9 / 30, "0001": 16 / 30}, abs=1e-4
        )

    def test_single_qubit_holds_the_only_excitation(self):
        """Edge case: with one qubit the single excitation can only be on that qubit."""
        # Arrange
        qv = QuantumVariable(1)

        # Act
        unbalanced_w_state(qv, np.array([5.0]))

        # Assert
        assert qv.get_measurement() == {"1": 1.0}

    def test_amplitude_count_must_match_qubit_count_raises(self):
        """Error case: as documented, 3 amplitudes for 4 qubits are rejected."""
        # Arrange
        qv = QuantumVariable(4)

        # Act / Assert
        with pytest.raises(ValueError, match=r"Length of amplitudes \(3\) must match qv.size \(4\)"):
            unbalanced_w_state(qv, np.array([1.0, 2.0, 3.0]))

    def test_complex_phase_is_kept(self):
        """Variant: the amplitude 1j for the first qubit keeps its phase, '10' gets the amplitude i/sqrt(2)."""
        # Arrange
        qv = QuantumVariable(2)

        # Act
        unbalanced_w_state(qv, np.array([1j, 1]))

        # Assert
        assert complex(qv.qs.statevector("function")({qv: "10"})) == pytest.approx(1j / np.sqrt(2), abs=1e-6)
