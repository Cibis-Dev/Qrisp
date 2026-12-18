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

"""Requirement-based tests for QuantumCircuit.append and QuantumCircuit.extend (REQ-K-0015 to REQ-K-0145).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import pytest

from qrisp import QuantumCircuit
from qrisp.circuit import CXGate, Qubit, XGate
from qrisp.circuit.standard_operations import Measurement


def _instructions(qc: QuantumCircuit) -> list[tuple[str, list[int], list[int]]]:
    """Return the name, qubit indices and clbit indices of every instruction."""
    return [
        (
            instr.op.name,
            [qc.qubits.index(qb) for qb in instr.qubits],
            [qc.clbits.index(cb) for cb in instr.clbits],
        )
        for instr in qc.data
    ]


def _circuit_with_named_qubits(*names: str) -> QuantumCircuit:
    qc = QuantumCircuit()
    for name in names:
        qc.add_qubit(Qubit(name))
    return qc


class TestReqK0144Append:
    """REQ-K-0144: QuantumCircuit provides a method append that adds an operation or instruction.

    Source: reference/Circuit Manipulation/generated/qrisp.QuantumCircuit.append.rst
    """

    def test_append_operation_to_qubits(self):
        """Normal case: a CX gate appended to the qubits 0 and 1 becomes the last instruction."""
        # Arrange
        qc = QuantumCircuit(2)

        # Act
        qc.append(CXGate(), [0, 1])

        # Assert
        assert _instructions(qc) == [("cx", [0, 1], [])]

    def test_append_composite_gate_to_every_second_qubit(self):
        """Edge case: as documented, a 4 qubit gate can be placed on the non adjacent qubits 0, 2, 4 and 6."""
        # Arrange
        multi_h_qc = QuantumCircuit(4)
        multi_h_qc.h(range(4))
        multi_h = multi_h_qc.to_gate(name="multi h")
        qc = QuantumCircuit(8)

        # Act
        qc.append(multi_h, [2 * i for i in range(4)])

        # Assert
        assert _instructions(qc) == [("multi h", [0, 2, 4, 6], [])]

    def test_append_with_wrong_number_of_qubits_raises(self):
        """Error case: a CX gate needs two qubits, one is rejected."""
        # Arrange
        qc = QuantumCircuit(2)

        # Act / Assert
        with pytest.raises(ValueError, match=r"Provided incorrect amount \(1\) of qubits for operation cx"):
            qc.append(CXGate(), [0])

    def test_append_instruction_ignores_given_qubits(self):
        """Variant: as documented, an Instruction keeps its own qubits and the qubits argument is ignored."""
        # Arrange
        qc = QuantumCircuit(2)
        qc.h(0)
        instruction = qc.data[0]

        # Act
        qc.append(instruction, [1])

        # Assert
        assert _instructions(qc) == [("h", [0], []), ("h", [0], [])]


class TestReqK0145AppendBroadcasting:
    """REQ-K-0145: append broadcasts list arguments and reuses scalar arguments for every list element.

    Source: reference/Circuit Manipulation/generated/qrisp.QuantumCircuit.append.rst
    """

    def test_scalar_control_is_reused_for_every_target(self):
        """Normal case: a CX with control 0 and targets [1, 2] becomes cx(0, 1) and cx(0, 2)."""
        # Arrange
        qc = QuantumCircuit(3)

        # Act
        qc.append(CXGate(), [0, [1, 2]])

        # Assert
        assert _instructions(qc) == [("cx", [0, 1], []), ("cx", [0, 2], [])]

    def test_empty_list_appends_nothing(self):
        """Edge case: a list with zero elements applies the operation zero times."""
        # Arrange
        qc = QuantumCircuit(2)

        # Act
        qc.append(XGate(), [[]])

        # Assert
        assert _instructions(qc) == []

    def test_lists_of_different_length_raise(self):
        """Error case: lists of length 2 and 3 cannot be paired element by element."""
        # Arrange
        qc = QuantumCircuit(4)

        # Act / Assert
        with pytest.raises(ValueError, match="Don't know how to combine appending arguments"):
            qc.append(CXGate(), [[0, 1], [2, 3, 1]])

    def test_qubit_and_clbit_lists_are_paired(self):
        """Variant: measuring the qubit list [0, 1, 2] into the clbit list [0, 1, 2] yields three measurements."""
        # Arrange
        qc = QuantumCircuit(3, 3)

        # Act
        qc.append(Measurement(), [[0, 1, 2]], [[0, 1, 2]])

        # Assert
        assert _instructions(qc) == [("measure", [0], [0]), ("measure", [1], [1]), ("measure", [2], [2])]


class TestReqK0015ExtendWithTranslation:
    """REQ-K-0015: extend maps qubits and clbits between source and target circuit via translation_dic.

    Source: reference/Circuit Manipulation/generated/qrisp.QuantumCircuit.extend.rst
    """

    def test_extend_with_reversed_qubit_order(self):
        """Normal case: as documented, mapping qubit i to qubit 3 - i mirrors the three controlled gates."""
        # Arrange
        extension = QuantumCircuit(4)
        extension.cx(0, 1)
        extension.cy(0, 2)
        extension.cz(0, 3)
        target = QuantumCircuit(4)
        translation_dic = {extension.qubits[i]: target.qubits[-1 - i] for i in range(4)}

        # Act
        target.extend(extension, translation_dic)

        # Assert
        assert _instructions(target) == [("cx", [3, 2], []), ("cy", [3, 1], []), ("cz", [3, 0], [])]

    def test_extend_smaller_circuit_into_part_of_larger_circuit(self):
        """Edge case: a 2 qubit circuit is placed on the qubits 2 and 0 of a 3 qubit circuit, qubit 1 stays unused."""
        # Arrange
        extension = QuantumCircuit(2)
        extension.cx(0, 1)
        target = QuantumCircuit(3)
        translation_dic = {extension.qubits[0]: target.qubits[2], extension.qubits[1]: target.qubits[0]}

        # Act
        target.extend(extension, translation_dic)

        # Assert
        assert _instructions(target) == [("cx", [2, 0], [])]

    def test_extend_with_unmapped_qubit_raises(self):
        """Error case: a qubit used by the source circuit but missing in translation_dic is rejected."""
        # Arrange
        extension = QuantumCircuit(2)
        extension.cx(0, 1)
        target = QuantumCircuit(2)
        translation_dic = {extension.qubits[0]: target.qubits[0]}

        # Act / Assert
        with pytest.raises(KeyError):
            target.extend(extension, translation_dic)

    def test_extend_maps_clbits(self):
        """Variant: classical bits are translated as well, so the measurement writes into the target clbit."""
        # Arrange
        extension = QuantumCircuit(1, 1)
        extension.measure(0, 0)
        target = QuantumCircuit(1, 1)
        translation_dic = {extension.qubits[0]: target.qubits[0], extension.clbits[0]: target.clbits[0]}

        # Act
        target.extend(extension, translation_dic)

        # Assert
        assert target.data[0].clbits[0] is target.clbits[0]
        assert _instructions(target) == [("measure", [0], [0])]


class TestReqK0016ExtendIdentityMapping:
    """REQ-K-0016: Without translation_dic, extend maps qubits by matching identifiers.

    Source: reference/Circuit Manipulation/generated/qrisp.QuantumCircuit.extend.rst
    """

    def test_extend_circuit_with_same_qubit_names(self):
        """Normal case: a clear copy has the same qubit names and receives all instructions."""
        # Arrange
        source = QuantumCircuit(2)
        source.h(0)
        source.cx(0, 1)
        target = source.clearcopy()

        # Act
        target.extend(source)

        # Assert
        assert _instructions(target) == [("h", [0], []), ("cx", [0, 1], [])]

    def test_extend_with_empty_circuit_changes_nothing(self):
        """Edge case: extending by a circuit without instructions leaves the target unchanged."""
        # Arrange
        target = QuantumCircuit(2)
        target.x(1)
        source = target.clearcopy()

        # Act
        target.extend(source)

        # Assert
        assert _instructions(target) == [("x", [1], [])]

    def test_extend_circuit_with_different_qubit_names_raises(self):
        """Error case: as documented, the identity mapping only works if the qubit names match."""
        # Arrange
        source = QuantumCircuit(2)
        source.h(0)
        target = QuantumCircuit(2)

        # Act / Assert
        with pytest.raises(ValueError, match="not present in circuit"):
            target.extend(source)

    def test_identity_mapping_follows_names_not_positions(self):
        """Variant: a gate on qubit 'q0' lands on 'q0' of the target even if it sits at another position there."""
        # Arrange
        source = _circuit_with_named_qubits("q0", "q1")
        source.h(0)
        target = _circuit_with_named_qubits("q1", "q0")

        # Act
        target.extend(source)

        # Assert
        assert _instructions(target) == [("h", [1], [])]
