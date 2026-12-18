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
"""Requirement-based tests for QuantumVariable (REQ-K-0017 to REQ-K-0191).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/.
"""

import numpy as np
import pytest

from qrisp import QuantumBool, QuantumFloat, QuantumSession, QuantumVariable, control, cx, h, mcx, ry, x


class TestReqK0017NamedQubitCollection:
    """REQ-K-0017: QuantumVariable represents a named collection of qubits.

    Source: reference/index.rst
    """

    def test_variable_holds_requested_number_of_named_qubits(self):
        """Normal case: the qubits are named after the variable and indexed in order."""
        # Arrange / Act
        qv = QuantumVariable(3, name="alice")

        # Assert
        assert qv.size == 3
        assert qv.name == "alice"
        assert [qb.identifier for qb in qv.reg] == ["alice.0", "alice.1", "alice.2"]

    def test_single_qubit_variable_is_accessible_by_index(self):
        """Edge case: a variable with one qubit exposes exactly that qubit via the [] operator."""
        # Arrange / Act
        qv = QuantumVariable(1, name="single")

        # Assert
        assert qv.size == 1
        assert qv[0] is qv.reg[0]
        assert qv[0].identifier == "single.0"

    def test_merging_sessions_with_identically_named_variables_raises(self):
        """Error case: two variables with the same fixed name cannot end up in one session."""
        # Arrange
        first = QuantumVariable(3, name="alice")
        second = QuantumVariable(3, name="alice")

        # Act / Assert
        with pytest.raises(Exception, match="identically named QuantumVariables"):
            cx(first, second)

    def test_name_is_inferred_from_python_variable(self):
        """Variant: without an explicit name, the name of the Python variable is used."""
        # Arrange / Act
        example_qv = QuantumVariable(3)

        # Assert
        assert example_qv.name == "example_qv"


class TestReqK0018DecodeBitstrings:
    """REQ-K-0018: QuantumVariable decodes bitstrings into human-readable values.

    Source: reference/index.rst
    """

    def test_decoder_returns_bitstring_with_first_qubit_first(self):
        """Normal case: the base decoder turns outcome 1 into the label '100'."""
        # Arrange
        qv = QuantumVariable(3)

        # Act
        label = qv.decoder(1)

        # Assert
        assert label == "100"

    def test_decoder_handles_smallest_and_largest_outcome(self):
        """Edge case: the outcomes 0 and 2**size - 1 decode to all zeros and all ones."""
        # Arrange
        qv = QuantumVariable(3)

        # Act
        smallest, largest = qv.decoder(0), qv.decoder(7)

        # Assert
        assert smallest == "000"
        assert largest == "111"

    def test_decoder_raises_for_outcome_exceeding_qubit_count(self):
        """Error case: an outcome that does not fit into the register is rejected."""
        # Arrange
        qv = QuantumVariable(3)

        # Act / Assert
        with pytest.raises(Exception, match="can't be represented as a 3 bit number"):
            qv.decoder(8)

    def test_subclass_decoder_returns_typed_value(self):
        """Variant: a QuantumFloat with exponent -1 decodes outcome 1 as 0.5."""
        # Arrange
        qf = QuantumFloat(3, -1, signed=False)

        # Act
        value = qf.decoder(1)

        # Assert
        assert value == 0.5


class TestReqK0019EncodeValues:
    """REQ-K-0019: QuantumVariable encodes human-readable values into bitstrings.

    Source: reference/index.rst
    """

    def test_slice_assignment_encodes_value(self):
        """Normal case: assigning 2.5 via [:] puts the variable into the state 2.5."""
        # Arrange
        qf = QuantumFloat(3, -1, signed=False)

        # Act
        qf[:] = 2.5

        # Assert
        assert qf.get_measurement() == {2.5: 1.0}

    def test_encode_largest_representable_value(self):
        """Edge case: the largest value of a 3 qubit QuantumFloat can be encoded."""
        # Arrange
        qf = QuantumFloat(3)

        # Act
        qf.encode(7)

        # Assert
        assert qf.get_measurement() == {7: 1.0}

    def test_encode_raises_for_qubits_that_are_not_fresh(self):
        """Error case: encoding into qubits that already had gates applied is rejected."""
        # Arrange
        qf = QuantumFloat(3, -1, signed=False)
        x(qf)

        # Act / Assert
        with pytest.raises(Exception, match="Tried to initialize qubits which are not fresh anymore"):
            qf.encode(2.5)

    def test_base_variable_encodes_bitstring_label(self):
        """Variant: a plain QuantumVariable encodes its bitstring label '101'."""
        # Arrange
        qv = QuantumVariable(3)

        # Act
        qv[:] = "101"

        # Assert
        assert qv.get_measurement() == {"101": 1.0}


class TestReqK0187Delete:
    """REQ-K-0187: QuantumVariable provides a method to delete itself.

    Source: reference/Core/QuantumVariable.rst
    """

    def test_delete_deallocates_all_qubits(self):
        """Normal case: after deletion the variable is marked deleted and its qubits are freed."""
        # Arrange
        qv = QuantumVariable(2)

        # Act
        qv.delete()

        # Assert
        assert qv.is_deleted()
        assert not any(qb.allocated for qb in qv.reg)

    def test_delete_with_verify_accepts_manually_uncomputed_qubits(self):
        """Edge case: verify=True passes once all gates have been reversed by hand."""
        # Arrange
        qv = QuantumVariable(2)
        x(qv[0])
        h(qv[1])
        x(qv[0])
        h(qv[1])

        # Act
        qv.delete(verify=True)

        # Assert
        assert qv.is_deleted()

    def test_delete_with_verify_raises_for_qubits_not_in_zero_state(self):
        """Error case: verify=True rejects qubits that are not back in the |0> state."""
        # Arrange
        qv = QuantumVariable(2)
        x(qv[0])
        h(qv[1])

        # Act / Assert
        with pytest.raises(Exception, match=r"Tried to delete qubits not in \|0> state"):
            qv.delete(verify=True)

    def test_gate_on_deleted_variable_raises(self):
        """Variant: applying a gate to a qubit of a deleted variable is rejected."""
        # Arrange
        qv = QuantumVariable(2)
        qv.delete()

        # Act / Assert
        with pytest.raises(Exception, match="unallocated qubit"):
            x(qv[0])


class TestReqK0188Measurement:
    """REQ-K-0188: QuantumVariable provides a method to perform measurements.

    Source: reference/Core/QuantumVariable.rst
    """

    def test_measurement_returns_decoded_probabilities(self):
        """Normal case: a qubit in superposition yields both decoded values with probability 0.5."""
        # Arrange
        qf = QuantumFloat(3, -1)
        qf[:] = 1
        h(qf[2])

        # Act
        result = qf.get_measurement()

        # Assert
        assert dict(result) == pytest.approx({1.0: 0.5, 3.0: 0.5})

    def test_measurement_of_untouched_variable_is_deterministic(self):
        """Edge case: a variable without gates is measured as all zeros with certainty."""
        # Arrange
        qv = QuantumVariable(3)

        # Act
        result = qv.get_measurement()

        # Assert
        assert result == {"000": 1.0}

    def test_measurement_inside_open_environment_raises(self):
        """Error case: measuring while a quantum environment is still open is rejected."""
        # Arrange
        control_qubit = QuantumBool()
        qf = QuantumFloat(2)

        # Act / Assert
        with pytest.raises(Exception, match="Tried to get measurement within open environment"):
            with control(control_qubit):
                qf.get_measurement()

    def test_measurement_of_entangled_ghz_state(self):
        """Variant: a five qubit GHZ state is only ever measured as all zeros or all ones."""
        # Arrange
        qv = QuantumVariable(5)
        h(qv[0])
        for i in range(1, qv.size):
            cx(qv[0], qv[i])

        # Act
        result = qv.get_measurement()

        # Assert
        assert dict(result) == pytest.approx({"00000": 0.5, "11111": 0.5})


class TestReqK0189MostLikely:
    """REQ-K-0189: QuantumVariable provides a method to determine the most likely value.

    Source: reference/Core/QuantumVariable.rst
    """

    def test_most_likely_returns_value_with_highest_probability(self):
        """Normal case: of the outcomes 1 (p~0.96) and 0 (p~0.04), the value 1 is returned."""
        # Arrange
        qf = QuantumFloat(3)
        ry(np.pi * 9 / 8, qf[0])

        # Act
        value = qf.most_likely()

        # Assert
        assert value == 1

    def test_most_likely_of_deterministic_state_returns_that_value(self):
        """Edge case: if only one outcome is possible, exactly that value is returned."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 6

        # Act
        value = qf.most_likely()

        # Assert
        assert value == 6

    def test_most_likely_of_deleted_variable_raises(self):
        """Error case: a deleted variable has no outcome to determine."""
        # Arrange
        qf = QuantumFloat(2)
        qf.delete()

        # Act / Assert
        with pytest.raises(Exception, match="Tried to get measurement from deleted QuantumVariable"):
            qf.most_likely()

    def test_most_likely_of_base_variable_returns_bitstring(self):
        """Variant: a plain QuantumVariable returns its most likely outcome as a bitstring."""
        # Arrange
        qv = QuantumVariable(3)
        x(qv[1])

        # Act
        value = qv.most_likely()

        # Assert
        assert value == "010"


class TestReqK0190Duplicate:
    """REQ-K-0190: QuantumVariable provides a method to duplicate itself.

    Source: reference/Core/QuantumVariable.rst
    """

    def test_duplicate_has_same_type_and_parameters(self):
        """Normal case: the duplicate is a QuantumFloat with the same size, exponent and sign."""
        # Arrange
        qf = QuantumFloat(4, -1, signed=True)

        # Act
        duplicate = qf.duplicate()

        # Assert
        assert type(duplicate) is QuantumFloat
        assert duplicate.size == qf.size
        assert duplicate.exponent == qf.exponent
        assert duplicate.signed == qf.signed

    def test_duplicate_starts_in_zero_state_on_new_qubits(self):
        """Edge case: the duplicate does not copy the state and leaves the original untouched."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 5

        # Act
        duplicate = qf.duplicate()

        # Assert
        assert set(duplicate.reg).isdisjoint(qf.reg)
        assert duplicate.get_measurement() == {0: 1.0}
        assert qf.get_measurement() == {5: 1.0}

    def test_duplicate_raises_for_name_already_used_in_target_session(self):
        """Error case: a duplicate cannot be registered under a name the target session already uses."""
        # Arrange
        qs = QuantumSession()
        QuantumVariable(2, qs=qs, name="taken")
        qv = QuantumVariable(2)

        # Act / Assert
        with pytest.raises(Exception, match="identically named QuantumVariables"):
            qv.duplicate(name="taken", qs=qs)

    def test_duplicate_with_init_copies_value(self):
        """Variant: with init=True the duplicate is initialized with the value of the original."""
        # Arrange
        qf = QuantumFloat(3)
        qf[:] = 5

        # Act
        duplicate = qf.duplicate(init=True)

        # Assert
        assert duplicate.get_measurement() == {5: 1.0}


class TestReqK0191Uncompute:
    """REQ-K-0191: QuantumVariable provides a method for uncomputation.

    Source: reference/Core/QuantumVariable.rst
    """

    def test_uncompute_deletes_result_and_keeps_inputs(self):
        """Normal case: an AND result is uncomputed while the inputs stay in superposition."""
        # Arrange
        inputs = QuantumVariable(2)
        h(inputs)
        result = QuantumVariable(1)
        mcx(inputs, result[0])

        # Act
        result.uncompute()

        # Assert
        assert result.is_deleted()
        assert dict(inputs.get_measurement()) == pytest.approx({"00": 0.25, "10": 0.25, "01": 0.25, "11": 0.25})

    def test_uncompute_of_untouched_variable_only_deletes_it(self):
        """Edge case: a variable without any gates can be uncomputed and is then deleted."""
        # Arrange
        qv = QuantumVariable(2)

        # Act
        qv.uncompute()

        # Assert
        assert qv.is_deleted()

    def test_uncompute_raises_for_non_qfree_gate(self):
        """Error case: a Hadamard creates superposition and therefore cannot be uncomputed."""
        # Arrange
        source = QuantumVariable(1)
        target = QuantumVariable(1)
        cx(source[0], target[0])
        h(target[0])

        # Act / Assert
        with pytest.raises(Exception, match="Tried to uncompute non-qfree instruction"):
            target.uncompute()

    def test_uncompute_with_do_it_false_is_deferred(self):
        """Variant: with do_it=False the variable is only uncomputed by the next regular uncompute call."""
        # Arrange
        inputs = QuantumVariable(2)
        h(inputs)
        deferred = QuantumVariable(1)
        mcx(inputs, deferred[0])
        immediate = QuantumVariable(1)
        cx(inputs[0], immediate[0])

        # Act
        deferred.uncompute(do_it=False)
        deleted_before = deferred.is_deleted()
        immediate.uncompute()

        # Assert
        assert not deleted_before
        assert deferred.is_deleted()
        assert immediate.is_deleted()
