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

"""Requirement-based tests for QuantumSession (REQ-K-0183 to REQ-K-0186).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import (
    QuantumBool,
    QuantumCircuit,
    QuantumFloat,
    QuantumSession,
    QuantumVariable,
    control,
    cx,
    h,
    mcx,
    sbp_mult,
    x,
)


def _product_of_three_and_five() -> QuantumFloat:
    """Calculate 3 * 5 with sbp_mult on 5 qubits each, as in the compile documentation example."""
    factor_0 = QuantumFloat(5)
    factor_0[:] = 3
    factor_1 = QuantumFloat(5)
    factor_1[:] = 5
    return sbp_mult(factor_0, factor_1)


class TestReqK0183Compile:
    """REQ-K-0183: QuantumSession provides a method to compile the circuit.

    Source: reference/Core/QuantumSession.rst
    """

    def test_compile_reuses_qubits_of_deleted_variables(self):
        """Normal case: a variable created after a deletion reuses the freed qubits in the compiled circuit."""
        # Arrange
        qs = QuantumSession()
        deleted = QuantumVariable(3, qs=qs)
        deleted.delete()
        kept = QuantumVariable(3, qs=qs)
        h(kept)

        # Act
        compiled = qs.compile()

        # Assert
        assert isinstance(compiled, QuantumCircuit)
        assert not isinstance(compiled, QuantumSession)
        assert qs.num_qubits() == 6
        assert compiled.num_qubits() == 3

    def test_compile_of_empty_session(self):
        """Edge case: a session without variables compiles to a circuit without qubits and instructions."""
        # Arrange
        qs = QuantumSession()

        # Act
        compiled = qs.compile()

        # Assert
        assert compiled.num_qubits() == 0
        assert len(compiled.data) == 0

    def test_workspace_trades_qubits_for_depth(self):
        """Variant: as documented, 4 workspace qubits raise the qubit count from 21 to 25 and reduce the depth."""
        # Arrange
        product = _product_of_three_and_five()

        # Act
        without_workspace = product.qs.compile(0)
        with_workspace = product.qs.compile(4)

        # Assert
        assert product.qs.num_qubits() == 45
        assert without_workspace.num_qubits() == 21
        assert with_workspace.num_qubits() == 25
        assert with_workspace.depth() < without_workspace.depth()

    def test_intended_measurements_remove_unneeded_gates(self):
        """Variant: if only the first qubit will be measured, the gate on the second qubit is removed."""
        # Arrange
        qv = QuantumVariable(2)
        h(qv[0])
        h(qv[1])

        # Act
        full = qv.qs.compile()
        reduced = qv.qs.compile(intended_measurements=[qv[0]])

        # Assert
        assert [instr.op.name for instr in full.data].count("h") == 2
        assert [instr.op.name for instr in reduced.data].count("h") == 1


class TestReqK0184Statevector:
    """REQ-K-0184: QuantumSession provides a method to calculate the statevector.

    Source: reference/Core/QuantumSession.rst
    """

    def test_statevector_function_returns_amplitudes(self):
        """Normal case: the documented sum 2 + (0.5 or 3.5) has the amplitudes 1/sqrt(2), -i/sqrt(2) and 0."""
        # Arrange
        qf_0 = QuantumFloat(3, -1)
        qf_1 = QuantumFloat(3, -1)
        qf_0[:] = 2
        qf_1[:] = {0.5: 1, 3.5: -1j}
        qf_res = qf_0 + qf_1

        # Act
        amplitude = qf_0.qs.statevector("function")

        # Assert
        assert amplitude({qf_0: 2, qf_1: 0.5, qf_res: 2.5}) == pytest.approx(1 / np.sqrt(2), abs=1e-5)
        assert amplitude({qf_0: 2, qf_1: 3.5, qf_res: 5.5}) == pytest.approx(-1j / np.sqrt(2), abs=1e-5)
        assert amplitude({qf_0: 2, qf_1: 3.5, qf_res: 4}) == pytest.approx(0, abs=1e-5)

    def test_statevector_of_untouched_variable_is_ground_state(self):
        """Edge case: without gates the whole amplitude lies on |00>."""
        # Arrange
        qv = QuantumVariable(2)

        # Act
        statevector = qv.qs.statevector("array")

        # Assert
        np.testing.assert_allclose(statevector, [1, 0, 0, 0], atol=1e-6)

    def test_statevector_inside_open_environment_raises(self):
        """Error case: the statevector cannot be evaluated while a quantum environment is open."""
        # Arrange
        control_bool = QuantumBool()
        qf = QuantumFloat(2)

        # Act / Assert
        with pytest.raises(Exception, match="Tried to evaluate statevector within open QuantumEnvironments"):
            with control(control_bool):
                qf.qs.statevector()

    def test_statevector_of_superposition(self):
        """Variant: after a Hadamard both basis states have the amplitude 1/sqrt(2)."""
        # Arrange
        qv = QuantumVariable(1)
        h(qv)

        # Act
        statevector = qv.qs.statevector("array")

        # Assert
        np.testing.assert_allclose(statevector, [1 / np.sqrt(2), 1 / np.sqrt(2)], atol=1e-6)


class TestReqK0185Depth:
    """REQ-K-0185: QuantumSession provides a method to determine the circuit depth (inherited from QuantumCircuit).

    Source: reference/Core/QuantumSession.rst
    """

    def test_depth_of_sequential_gates(self):
        """Normal case: H followed by two dependent CNOTs has the depth 3."""
        # Arrange
        qv = QuantumVariable(3)
        h(qv[0])
        cx(qv[0], qv[1])
        cx(qv[1], qv[2])

        # Act
        depth = qv.qs.depth()

        # Assert
        assert depth == 3

    def test_depth_of_parallel_gates(self):
        """Edge case: three Hadamards on different qubits run in parallel and form a single layer."""
        # Arrange
        qv = QuantumVariable(3)
        h(qv)

        # Act
        depth = qv.qs.depth()

        # Assert
        assert depth == 1

    def test_depth_with_custom_depth_indicator(self):
        """Variant: if a CNOT counts as 5 time steps, H followed by a CNOT has the depth 6."""
        # Arrange
        qv = QuantumVariable(2)
        h(qv[0])
        cx(qv[0], qv[1])

        # Act
        depth = qv.qs.depth(depth_indicator=lambda op: 5 if op.name == "cx" else 1)

        # Assert
        assert depth == 6

    def test_composite_gate_counts_as_one_layer_without_transpiling(self):
        """Variant: as documented, a composite gate counts as one layer unless it is transpiled first."""
        # Arrange
        bell_circuit = QuantumCircuit(2)
        bell_circuit.h(0)
        bell_circuit.cx(0, 1)
        qv = QuantumVariable(2)
        qv.qs.append(bell_circuit.to_gate(name="bell"), qv.reg)

        # Act
        transpiled_depth = qv.qs.depth()
        composite_depth = qv.qs.depth(transpile=False)

        # Assert
        assert transpiled_depth == 2
        assert composite_depth == 1


class TestReqK0186CnotCount:
    """REQ-K-0186: QuantumSession provides a method to determine the number of CNOT gates.

    Source: reference/Core/QuantumSession.rst
    """

    def test_cnot_count_of_chain(self):
        """Normal case: two CNOTs are counted as 2."""
        # Arrange
        qv = QuantumVariable(3)
        h(qv[0])
        cx(qv[0], qv[1])
        cx(qv[1], qv[2])

        # Act
        count = qv.qs.cnot_count()

        # Assert
        assert count == 2

    def test_cnot_count_without_cnot(self):
        """Edge case: a session containing only Hadamards has no CNOTs."""
        # Arrange
        qv = QuantumVariable(2)
        h(qv)

        # Act
        count = qv.qs.cnot_count()

        # Assert
        assert count == 0

    def test_cnot_count_inside_open_environment_raises(self):
        """Error case: CNOTs cannot be counted while a quantum environment is open."""
        # Arrange
        control_bool = QuantumBool()
        qf = QuantumFloat(2)

        # Act / Assert
        with pytest.raises(Exception, match="environments"):
            with control(control_bool):
                x(qf)
                qf.qs.cnot_count()

    def test_cnot_count_of_decomposed_toffoli(self):
        """Variant: a Toffoli gate (X with two controls) is decomposed into 6 CNOTs."""
        # Arrange
        controls = QuantumVariable(2)
        target = QuantumBool()
        mcx(controls, target)

        # Act
        count = controls.qs.cnot_count()

        # Assert
        assert count == 6
