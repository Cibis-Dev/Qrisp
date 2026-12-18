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

"""Requirement-based tests for the multi-controlled phase gate mcp (REQ-K-0092, REQ-K-0093).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import QuantumVariable, h, mcp


def _amplitudes(qv: QuantumVariable) -> dict[str, complex]:
    """Return the amplitude of every basis state, keyed by its bitstring."""
    amplitude = qv.qs.statevector("function")
    labels = [qv.decoder(i) for i in range(2**qv.size)]
    return {label: complex(amplitude({qv: label})) for label in labels}


def _negative_labels(qv: QuantumVariable) -> list[str]:
    """Return the basis states with a negative amplitude, i.e. those that received the phase pi."""
    return [label for label, value in _amplitudes(qv).items() if value.real < 0]


def _uniform_variable(size: int) -> QuantumVariable:
    qv = QuantumVariable(size)
    h(qv)
    return qv


def _gate_counts(size: int, method: str) -> dict[str, int]:
    """Count the gates of an mcp on size qubits after compiling and transpiling it."""
    qv = QuantumVariable(size)
    mcp(np.pi / 3, qv, method=method)
    return dict(qv.qs.compile().transpile().count_ops())


class TestReqK0092MultiControlledPhase:
    """REQ-K-0092: The system applies a multi-controlled phase gate.

    Source: reference/Primitives/generated/qrisp.mcp.rst
    """

    def test_phase_is_applied_only_if_all_qubits_are_one(self):
        """Normal case: with phase pi on 3 qubits in superposition, only '111' changes its sign."""
        # Arrange
        qv = _uniform_variable(3)

        # Act
        mcp(np.pi, qv)

        # Assert
        assert _negative_labels(qv) == ["111"]

    def test_single_qubit_acts_like_phase_gate(self):
        """Edge case: without further control qubits, mcp is a plain phase gate on '1'."""
        # Arrange
        qv = _uniform_variable(1)

        # Act
        mcp(np.pi, qv)

        # Assert
        assert _negative_labels(qv) == ["1"]

    def test_ctrl_state_selects_other_basis_state(self):
        """Variant: with ctrl_state '010' the phase is applied to '010' instead of '111'."""
        # Arrange
        qv = _uniform_variable(3)

        # Act
        mcp(np.pi, qv, ctrl_state="010")

        # Assert
        assert _negative_labels(qv) == ["010"]

    def test_arbitrary_phase_is_applied(self):
        """Variant: the phase pi/2 multiplies the amplitude of '11' by i instead of only flipping the sign."""
        # Arrange
        qv = _uniform_variable(2)

        # Act
        mcp(np.pi / 2, qv)

        # Assert
        assert _amplitudes(qv)["11"] == pytest.approx(0.5j, abs=1e-6)


class TestReqK0093McpMethods:
    """REQ-K-0093: mcp supports the synthesis methods gray, balauca and auto.

    Source: reference/Primitives/generated/qrisp.mcp.rst
    """

    def test_all_methods_produce_the_same_state(self):
        """Normal case: gray, balauca and auto lead to the same amplitudes on 3 qubits."""
        # Arrange
        variables = {method: _uniform_variable(3) for method in ("gray", "balauca", "auto")}

        # Act
        for method, qv in variables.items():
            mcp(np.pi, qv, method=method)

        # Assert
        states = [_amplitudes(qv) for qv in variables.values()]
        assert all(state == pytest.approx(states[0]) for state in states)

    def test_auto_switches_from_gray_to_balauca_at_four_qubits(self):
        """Edge case: as documented, auto uses gray below 4 qubits and balauca from 4 qubits on."""
        # Arrange
        below, at_threshold = 3, 4

        # Act
        auto_below, gray_below = _gate_counts(below, "auto"), _gate_counts(below, "gray")
        auto_at, balauca_at = _gate_counts(at_threshold, "auto"), _gate_counts(at_threshold, "balauca")

        # Assert
        assert auto_below == gray_below
        assert auto_at == balauca_at

    def test_unknown_method_raises(self):
        """Error case: a method that is not documented is rejected."""
        # Arrange
        qv = QuantumVariable(3)

        # Act / Assert
        with pytest.raises(Exception, match="Don't know method magic"):
            mcp(np.pi, qv, method="magic")

    def test_balauca_on_five_qubits(self):
        """Variant: balauca on 5 qubits also marks only '11111'."""
        # Arrange
        qv = _uniform_variable(5)

        # Act
        mcp(np.pi, qv, method="balauca")

        # Assert
        assert _negative_labels(qv) == ["11111"]
