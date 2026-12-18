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

"""Requirement-based tests for the Quantum Fourier Transform and Quantum Phase Estimation (REQ-K-0107, REQ-K-0108).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import QFT, QPE, QuantumFloat, QuantumVariable, h, multi_measurement, p, x

DOCUMENTED_QPE_RESULT = {("00", 0.0): 0.25, ("10", 0.5): 0.25, ("01", 0.125): 0.25, ("11", 0.625): 0.25}


def _documented_unitary(qv):
    """Unitary of the QPE documentation example with the phases 0.5 and 0.125."""
    p(0.5 * 2 * np.pi, qv[0])
    p(0.125 * 2 * np.pi, qv[1])


def _documented_unitary_with_iterations(qv, iter=None):
    """Unitary of the iter_spec documentation example, which bundles iter repetitions into one call."""
    p(0.5 * 2 * np.pi * iter, qv[0])
    p(0.125 * 2 * np.pi * iter, qv[1])


class TestReqK0107QuantumFourierTransform:
    """REQ-K-0107: The system provides an implementation of the Quantum Fourier Transform (QFT).

    Source: reference/Primitives/index.rst, reference/Jasp/Ported Features.rst
    """

    def test_qft_of_zero_state_is_uniform_superposition(self):
        """Normal case: the QFT turns |000> into an equal superposition of all 8 values."""
        # Arrange
        qf = QuantumFloat(3)

        # Act
        QFT(qf)

        # Assert
        assert dict(qf.get_measurement()) == pytest.approx({i: 0.125 for i in range(8)})

    def test_inverse_qft_restores_input(self):
        """Edge case: the QFT followed by the inverse QFT (inv=True) returns the value 5 unchanged."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 5
        QFT(qf)

        # Act
        QFT(qf, inv=True)

        # Assert
        assert qf.get_measurement() == {5: 1.0}

    def test_qft_reveals_period_of_input(self):
        """Variant: the values {0, 2, 4, 6} with period 2 are transformed into the peaks {0, 4}."""
        # Arrange
        qf = QuantumFloat(3)
        h(qf[1])
        h(qf[2])

        # Act
        QFT(qf)

        # Assert
        assert dict(qf.get_measurement()) == pytest.approx({0: 0.5, 4: 0.5})

    def test_qft_on_single_qubit_acts_like_hadamard(self):
        """Variant: on one qubit the QFT is a Hadamard gate and yields 0 and 1 with probability 0.5 each."""
        # Arrange
        qf = QuantumFloat(1)

        # Act
        QFT(qf)

        # Assert
        assert dict(qf.get_measurement()) == pytest.approx({0: 0.5, 1: 0.5})


class TestReqK0108QuantumPhaseEstimation:
    """REQ-K-0108: The system provides an implementation of Quantum Phase Estimation (QPE).

    Source: reference/Primitives/index.rst, reference/Jasp/Ported Features.rst
    """

    def test_qpe_estimates_documented_phases(self):
        """Normal case: as documented, the phases 0.5 and 0.125 and their sum 0.625 are estimated exactly."""
        # Arrange
        qv = QuantumVariable(2)
        h(qv)

        # Act
        result = QPE(qv, _documented_unitary, precision=3)

        # Assert
        assert dict(multi_measurement([qv, result])) == pytest.approx(DOCUMENTED_QPE_RESULT)

    def test_qpe_of_identity_yields_phase_zero(self):
        """Edge case: a unitary without effect has the phase 0, which is estimated with certainty."""
        # Arrange
        qv = QuantumVariable(1)
        x(qv)

        # Act
        result = QPE(qv, lambda _: None, precision=2)

        # Assert
        assert result.get_measurement() == {0.0: 1.0}

    def test_qpe_without_precision_raises(self):
        """Error case: as documented, QPE needs a precision or a target."""
        # Arrange
        qv = QuantumVariable(1)

        # Act / Assert
        with pytest.raises(Exception, match="without precision specification"):
            QPE(qv, lambda _: None)

    def test_iter_spec_gives_same_estimate(self):
        """Variant: as documented, bundling the repetitions with iter_spec=True yields the same estimate."""
        # Arrange
        qv = QuantumVariable(2)
        h(qv)

        # Act
        result = QPE(qv, _documented_unitary_with_iterations, precision=3, iter_spec=True)

        # Assert
        assert dict(multi_measurement([qv, result])) == pytest.approx(DOCUMENTED_QPE_RESULT)
