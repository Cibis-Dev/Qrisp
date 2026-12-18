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

"""Requirement-based tests for the CircuitPass module (REQ-K-0141, REQ-K-0142, REQ-K-0143).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import numpy as np
import pytest

from qrisp import (
    CircuitPass,
    PassManager,
    QuantumCircuit,
    QuantumSession,
    combine_single_qubit_gates,
    commute_swaps,
    convert_to_cz,
    fuse_adjacents,
)


def _documented_circuit():
    """Circuit of the documented pipeline example, in which all gates cancel each other."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.h(0)
    qc.h(0)
    return qc


def _bell_with_redundant_pair():
    """Bell circuit with two additional CNOT gates that cancel each other."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.cx(0, 1)
    return qc


def _measured_hadamard():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc


@CircuitPass
def _identity_pass(qc):
    """Return the circuit unchanged."""
    return qc


@CircuitPass
def _prepend_x_pass(qc):
    """Put an X gate in front, so that the pass deliberately changes the circuit's behavior."""
    new_qc = qc.clearcopy()
    new_qc.x(0)
    for instruction in qc.data:
        new_qc.append(instruction)
    return new_qc


@CircuitPass
def _z_to_rz_pass(qc):
    """Replace every Z gate with RZ(pi), which is the same gate up to a global phase."""
    new_qc = qc.clearcopy()
    for instruction in qc.data:
        if instruction.op.name == "z":
            new_qc.rz(np.pi, instruction.qubits[0])
        else:
            new_qc.append(instruction)
    return new_qc


class TestReqK0141CircuitPassDecoratorAndWrapper:
    """REQ-K-0141: The system provides a CircuitPass module that can be used as a decorator or as a wrapper.

    Source: reference/Circuit Manipulation/Pass Management/index.rst
    """

    def test_decorator_keeps_name_and_forwards_call(self):
        """Normal case: @CircuitPass keeps name and docstring of the function and forwards the call to it."""
        # Arrange
        qc = QuantumCircuit(1)
        qc.x(0)

        # Act
        result = _identity_pass(qc)

        # Assert
        assert isinstance(_identity_pass, CircuitPass)
        assert (_identity_pass.__name__, _identity_pass.__doc__) == ("_identity_pass", "Return the circuit unchanged.")
        assert result is qc

    def test_explicit_wrapper_around_plain_function(self):
        """Variant: CircuitPass(function) wraps an existing function, and the wrapped pass returns a QuantumCircuit."""

        # Arrange
        def copy_circuit(qc):
            return qc.copy()

        wrapped = CircuitPass(copy_circuit)

        # Act
        result = wrapped(_documented_circuit())

        # Assert
        assert isinstance(wrapped, CircuitPass)
        assert wrapped.__name__ == "copy_circuit"
        assert len(result.data) == 4

    def test_plain_function_is_not_accepted_by_pass_manager(self):
        """Error case: a PassManager only accepts CircuitPass objects, so an unwrapped function raises TypeError."""

        # Arrange
        def plain(qc):
            return qc

        pm = PassManager()

        # Act / Assert
        with pytest.raises(TypeError, match="PassManager only accepts CircuitPass or PassManager instances"):
            pm += plain

    def test_documented_pipeline_of_builtin_passes(self):
        """Variant: built-in passes like convert_to_cz() are CircuitPasses and the doc pipeline empties the circuit."""
        # Arrange
        pm = PassManager()
        pm += fuse_adjacents
        pm += commute_swaps
        pm += combine_single_qubit_gates

        # Act
        optimized = pm.run(_documented_circuit())

        # Assert
        assert isinstance(convert_to_cz(), CircuitPass)
        assert len(optimized.data) == 0


class TestReqK0142CircuitPassTypeSafety:
    """REQ-K-0142: The CircuitPass module enforces type safety for QuantumCircuit to QuantumCircuit transformations.

    Source: reference/Circuit Manipulation/Pass Management/index.rst
    """

    def test_non_circuit_input_is_rejected(self):
        """Normal case: passing a list instead of a QuantumCircuit raises TypeError."""
        # Act / Assert
        with pytest.raises(TypeError, match="expected a QuantumCircuit as input, got list"):
            _identity_pass([1, 2])

    def test_quantum_session_is_accepted_as_circuit(self):
        """Edge case: a QuantumSession is a subclass of QuantumCircuit and therefore passes the type check."""
        # Arrange
        qs = QuantumSession()

        # Act
        result = _identity_pass(qs)

        # Assert
        assert result is qs

    def test_non_circuit_output_is_rejected(self):
        """Error case: a wrapped function that returns None instead of a circuit raises TypeError."""

        # Arrange
        @CircuitPass
        def forgets_return(qc):
            qc.x(0)

        # Act / Assert
        with pytest.raises(TypeError, match="but it returned NoneType"):
            forgets_return(QuantumCircuit(1))

    def test_extra_or_keyword_arguments_are_rejected(self):
        """Variant: a pass takes exactly one positional circuit, two circuits or a keyword argument raise TypeError."""
        # Arrange
        qc = QuantumCircuit(1)

        # Act / Assert
        with pytest.raises(TypeError, match="got 2 positional and 0 keyword arguments"):
            _identity_pass(qc, qc)
        with pytest.raises(TypeError, match="got 0 positional and 1 keyword arguments"):
            _identity_pass(qc=qc)


class TestReqK0143CircuitPassVerification:
    """REQ-K-0143: The CircuitPass module provides built-in verification capabilities.

    Source: reference/Circuit Manipulation/Pass Management/index.rst
    """

    def test_compare_unitary_confirms_correct_pass(self):
        """Normal case: fuse_adjacents removes a redundant CNOT pair and compare_unitary confirms the same unitary."""
        # Arrange
        qc = _bell_with_redundant_pair()

        # Act
        same_unitary = fuse_adjacents.compare_unitary(qc)

        # Assert
        assert same_unitary is True

    def test_global_phase_is_ignored_only_on_request(self):
        """Edge case: z and rz(pi) differ only by a global phase, which is ignored only with ignore_gphase=True."""
        # Arrange
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.z(0)

        # Act
        strict = _z_to_rz_pass.compare_unitary(qc)
        relaxed = _z_to_rz_pass.compare_unitary(qc, ignore_gphase=True)

        # Assert
        assert (strict, relaxed) == (False, True)

    def test_compare_unitary_rejects_measurements(self):
        """Error case: compare_unitary refuses circuits with measurements and raises ValueError."""
        # Act / Assert
        with pytest.raises(ValueError, match="contains measurement instructions"):
            fuse_adjacents.compare_unitary(_measured_hadamard())

    def test_compare_measurement_detects_wrong_pass(self):
        """Variant: compare_measurement accepts fuse_adjacents but detects a pass that adds X before measuring."""
        # Arrange
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)

        # Act
        correct = fuse_adjacents.compare_measurement(_measured_hadamard())
        wrong = _prepend_x_pass.compare_measurement(qc)

        # Assert
        assert (correct, wrong) == (True, False)

    def test_verification_leaves_original_circuit_untouched(self):
        """Variant: compare_unitary works on a copy, so the checked circuit keeps all four gates."""
        # Arrange
        qc = _bell_with_redundant_pair()

        # Act
        _prepend_x_pass.compare_unitary(qc)

        # Assert
        assert [instruction.op.name for instruction in qc.data] == ["h", "cx", "cx", "cx"]
