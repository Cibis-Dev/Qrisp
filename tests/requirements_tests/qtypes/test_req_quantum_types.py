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

"""Requirement-based tests for QuantumChar, QuantumString and custom quantum types (REQ-K-0020 to REQ-K-0140).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import datetime

import pytest

from qrisp import (
    QuantumArray,
    QuantumBool,
    QuantumChar,
    QuantumFloat,
    QuantumModulus,
    QuantumString,
    QuantumVariable,
    h,
    x,
)

BASIC_QUANTUM_TYPES = (QuantumFloat, QuantumBool, QuantumModulus, QuantumChar)
START_DATE = datetime.date(2023, 3, 7)


class _QuantumDate(QuantumVariable):
    """Custom quantum type from the Qrisp documentation that represents dates."""

    def __init__(self, size, starting_date):
        self.starting_date = starting_date
        QuantumVariable.__init__(self, size)

    def decoder(self, i):
        return self.starting_date + datetime.timedelta(i)


class _TupleDecodedVariable(QuantumVariable):
    """Custom quantum type whose decoder returns tuples, which are hashable."""

    def decoder(self, i):
        return (i % 2, i // 2)


class _FrozensetDecodedVariable(QuantumVariable):
    """Custom quantum type whose decoder returns frozensets, which are hashable."""

    def decoder(self, i):
        return frozenset({i})


class _ListDecodedVariable(QuantumVariable):
    """Custom quantum type whose decoder returns lists, which are not hashable."""

    def decoder(self, i):
        return [i]


class TestReqK0020QuantumChar:
    """REQ-K-0020: The system provides the type QuantumChar for symbolic character computations.

    Source: reference/index.rst
    """

    def test_quantum_char_holds_encoded_character(self):
        """Normal case: a QuantumChar set to 'f' is measured as 'f'."""
        # Arrange
        q_ch = QuantumChar()

        # Act
        q_ch[:] = "f"

        # Assert
        assert q_ch.get_measurement() == {"f": 1.0}

    def test_nisq_alphabet_spans_documented_first_and_last_character(self):
        """Edge case: in NISQ mode 5 qubits cover the 32 characters from 'a' to ','."""
        # Arrange
        q_ch = QuantumChar()

        # Act
        first, last = q_ch.decoder(0), q_ch.decoder(31)

        # Assert
        assert q_ch.size == 5
        assert first == "a"
        assert last == ","

    def test_character_outside_nisq_alphabet_raises(self):
        """Error case: the upper case 'A' is not part of the NISQ alphabet."""
        # Arrange
        q_ch = QuantumChar()

        # Act / Assert
        with pytest.raises(Exception, match="Value A not supported by encoder"):
            q_ch.encode("A")

    def test_comparison_of_superposed_character_yields_quantum_bool(self):
        """Variant: a character that is 'a' or 'b' equals 'a' with probability 0.5."""
        # Arrange
        q_ch = QuantumChar()
        q_ch[:] = {"a": 1, "b": 1}

        # Act
        is_a = q_ch == "a"

        # Assert
        assert isinstance(is_a, QuantumBool)
        assert dict(is_a.get_measurement()) == pytest.approx({False: 0.5, True: 0.5})


class TestReqK0021QuantumString:
    """REQ-K-0021: The system provides the type QuantumString for symbolic string computations.

    Source: reference/index.rst
    """

    def test_quantum_string_holds_encoded_text(self):
        """Normal case: a QuantumString set to 'hello world' is measured as 'hello world'."""
        # Arrange
        q_str = QuantumString(size=len("hello world"))

        # Act
        q_str[:] = "hello world"

        # Assert
        assert q_str.get_measurement() == {"hello world": 1.0}

    def test_single_character_string(self):
        """Edge case: a QuantumString of length 1 holds a single blank."""
        # Arrange
        q_str = QuantumString(size=1)

        # Act
        q_str[:] = " "

        # Assert
        assert q_str.get_measurement() == {" ": 1.0}

    def test_concatenation_with_unsupported_type_raises(self):
        """Error case: a QuantumString cannot be extended by an integer."""
        # Arrange
        q_str = QuantumString(size=2)
        q_str[:] = "ab"

        # Act / Assert
        with pytest.raises(Exception, match="Don't know how to concatenate with type"):
            q_str += 5

    def test_concatenated_strings_form_combined_text(self):
        """Variant: 'hello', ' ' and 'world' are concatenated to 'hello world'."""
        # Arrange
        hello = QuantumString(size=len("hello"))
        blank = QuantumString(size=1)
        world = QuantumString(size=len("world"))
        hello[:] = "hello"
        blank[:] = " "
        world[:] = "world"

        # Act
        hello += blank + world

        # Assert
        assert hello.get_measurement() == {"hello world": 1.0}


class TestReqK0137TypesSubclassQuantumVariable:
    """REQ-K-0137: The quantum types provided by Qrisp are subclasses of QuantumVariable.

    Source: reference/Quantum Types/index.rst
    """

    def test_basic_quantum_types_are_subclasses(self):
        """Normal case: QuantumFloat, QuantumBool, QuantumModulus and QuantumChar inherit from QuantumVariable."""
        # Arrange
        quantum_types = BASIC_QUANTUM_TYPES

        # Act
        non_subclasses = [t.__name__ for t in quantum_types if not issubclass(t, QuantumVariable)]

        # Assert
        assert non_subclasses == []

    def test_smallest_quantum_type_instance_is_quantum_variable(self):
        """Edge case: a QuantumBool with only one qubit is a QuantumVariable."""
        # Arrange / Act
        qbl = QuantumBool()

        # Assert
        assert isinstance(qbl, QuantumVariable)
        assert qbl.size == 1

    def test_each_basic_quantum_type_defines_its_own_decoder(self):
        """Variant: every basic type overrides the decoder, which is what makes it a quantum type."""
        # Arrange
        quantum_types = BASIC_QUANTUM_TYPES

        # Act
        without_own_decoder = [t.__name__ for t in quantum_types if t.decoder is QuantumVariable.decoder]

        # Assert
        assert without_own_decoder == []

    def test_quantum_string_is_documented_exception(self):
        """Variant: QuantumString is a QuantumArray and, as documented, no QuantumVariable subclass."""
        # Arrange / Act
        string_type = QuantumString

        # Assert
        assert issubclass(string_type, QuantumArray)
        assert not issubclass(string_type, QuantumVariable)


class TestReqK0139CustomQuantumType:
    """REQ-K-0139: Custom quantum types can be created by inheriting from QuantumVariable and adapting the decoder.

    Source: reference/Quantum Types/index.rst
    """

    def test_custom_date_type_from_documentation(self):
        """Normal case: the documented QuantumDate returns dates with the probabilities of the amplitudes."""
        # Arrange
        tomorrow = START_DATE + datetime.timedelta(1)
        even_later = START_DATE + datetime.timedelta(4)
        qd = _QuantumDate(size=3, starting_date=START_DATE)

        # Act
        qd[:] = {START_DATE: 1j, tomorrow: 0.5, even_later: -0.5}

        # Assert
        assert dict(qd.get_measurement()) == pytest.approx(
            {START_DATE: 2 / 3, tomorrow: 1 / 6, even_later: 1 / 6}, abs=1e-4
        )

    def test_single_qubit_custom_type(self):
        """Edge case: a QuantumDate with one qubit in superposition yields two dates."""
        # Arrange
        qd = _QuantumDate(size=1, starting_date=START_DATE)

        # Act
        h(qd[0])

        # Assert
        assert dict(qd.get_measurement()) == pytest.approx({START_DATE: 0.5, START_DATE + datetime.timedelta(1): 0.5})

    def test_encoding_value_outside_decoder_range_raises(self):
        """Error case: a 2 qubit QuantumDate covers only 4 days, so a date 10 days later is rejected."""
        # Arrange
        qd = _QuantumDate(size=2, starting_date=START_DATE)

        # Act / Assert
        with pytest.raises(Exception, match="not supported by encoder"):
            qd.encode(START_DATE + datetime.timedelta(10))

    def test_custom_type_supports_comparison_with_classical_value(self):
        """Variant: the custom type inherits the comparison of QuantumVariable."""
        # Arrange
        even_later = START_DATE + datetime.timedelta(4)
        qd = _QuantumDate(size=3, starting_date=START_DATE)
        qd[:] = even_later

        # Act
        is_even_later = qd == even_later

        # Assert
        assert is_even_later.get_measurement() == {True: 1.0}


class TestReqK0140HashableDecoderResults:
    """REQ-K-0140: The decoder of a custom quantum type returns hashable values.

    Source: reference/Quantum Types/index.rst
    """

    def test_tuple_results_are_usable_as_outcomes(self):
        """Normal case: a decoder returning tuples yields tuples as measurement outcomes."""
        # Arrange
        qv = _TupleDecodedVariable(2)

        # Act
        h(qv[0])

        # Assert
        assert dict(qv.get_measurement()) == pytest.approx({(0, 0): 0.5, (1, 0): 0.5})

    def test_frozenset_results_are_usable_as_outcomes(self):
        """Edge case: a frozenset is the hashable counterpart of a set and works as outcome."""
        # Arrange
        qv = _FrozensetDecodedVariable(1)

        # Act
        h(qv[0])

        # Assert
        assert dict(qv.get_measurement()) == pytest.approx({frozenset({0}): 0.5, frozenset({1}): 0.5})

    def test_list_results_raise_when_reading_measurement(self):
        """Error case: a decoder returning lists fails as soon as the measurement result is read."""
        # Arrange
        qv = _ListDecodedVariable(2)
        x(qv[0])
        result = qv.get_measurement()

        # Act / Assert
        with pytest.raises(TypeError, match="unhashable type: 'list'"):
            dict(result)

    def test_list_results_raise_explicitly_when_plotting(self):
        """Variant: with plot=True the unhashable outcome is reported before anything is plotted."""
        # Arrange
        qv = _ListDecodedVariable(2)

        # Act / Assert
        with pytest.raises(Exception, match=r"Outcome value \[0\] is not hashable"):
            qv.get_measurement(plot=True)
