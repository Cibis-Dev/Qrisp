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

"""Requirement-based tests for the terminal_sampling decorator (REQ-K-0103, REQ-K-0104).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import pytest

from qrisp import QuantumArray, QuantumBool, QuantumFloat, cx, h, measure, x
from qrisp.jasp import terminal_sampling


def _coin():
    qf = QuantumFloat(1)
    h(qf)
    return qf


def _five():
    qf = QuantumFloat(3)
    x(qf[0])
    x(qf[2])
    return qf


def _documented_kernel(i):
    """Kernel of the documentation example, which entangles qubit i of a QuantumFloat with a QuantumBool."""
    qf = QuantumFloat(8)
    qbl = QuantumBool()
    h(qf[i])
    cx(qf[i], qbl[0])
    return qf, qbl


class TestReqK0103TerminalSamplingSimulation:
    """REQ-K-0103: terminal_sampling lets the compiler simulate the program with a statevector simulator.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb
    """

    def test_default_returns_exact_probabilities(self):
        """Normal case: without shots the simulated state gives the exact probabilities 0.5 and 0.5 for a coin."""
        # Arrange
        sampler = terminal_sampling(_coin)

        # Act
        result = sampler()

        # Assert
        assert result == {0.0: 0.5, 1.0: 0.5}

    def test_deterministic_program_has_probability_one(self):
        """Edge case: a program without superposition yields the single value 5 with probability 1."""
        # Arrange
        sampler = terminal_sampling(_five)

        # Act
        result = sampler()

        # Assert
        assert result == {5.0: 1.0}

    def test_classical_return_value_is_rejected(self):
        """Error case: as documented, classical return values are not supported, a measured value raises ValueError."""

        # Arrange
        @terminal_sampling
        def classical_kernel():
            return measure(_coin())

        # Act / Assert
        with pytest.raises(ValueError, match="does not support classical return values"):
            classical_kernel()

    def test_interference_needs_amplitudes(self):
        """Variant: two Hadamard gates cancel to 0 with probability 1, which only a statevector simulation shows."""

        # Arrange
        @terminal_sampling
        def double_hadamard():
            qf = QuantumFloat(1)
            h(qf)
            h(qf)
            return qf

        # Act
        result = double_hadamard()

        # Assert
        assert result == {0.0: 1.0}


class TestReqK0104TerminalSamplingDistribution:
    """REQ-K-0104: The terminal_sampling decorator samples the final measurement distribution automatically.

    Source: general/tutorial/BE_tutorial/BE_vol1.ipynb
    """

    def test_shots_give_counts_that_add_up(self):
        """Normal case: 1000 shots on a coin give integer counts for 0 and 1 that add up to 1000."""
        # Arrange
        sampler = terminal_sampling(_coin, shots=1000)

        # Act
        result = sampler()

        # Assert
        assert set(result) == {0.0, 1.0}
        assert sum(result.values()) == 1000
        assert all(isinstance(count, int) for count in result.values())
        assert 400 < result[0.0] < 600

    def test_deterministic_program_puts_all_shots_on_one_value(self):
        """Edge case: with 50 shots on a program that always yields 5, all 50 shots land on 5."""
        # Arrange
        sampler = terminal_sampling(_five, shots=50)

        # Act
        result = sampler()

        # Assert
        assert result == {5.0: 50}

    def test_negative_shot_count_is_rejected(self):
        """Error case: a negative shot count raises ValueError, the message wrongly speaks of classical returns."""
        # Arrange
        sampler = terminal_sampling(_coin, shots=-5)

        # Act / Assert
        with pytest.raises(ValueError):
            sampler()

    def test_documented_example_with_two_return_values(self):
        """Variant: the documented kernel returns a QuantumFloat and a QuantumBool, so the keys are value pairs."""
        # Arrange
        sampler = terminal_sampling(_documented_kernel, shots=1000)

        # Act
        result = sampler(2)

        # Assert
        assert set(result) == {(0.0, False), (4.0, True)}
        assert sum(result.values()) == 1000

    def test_quantum_array_is_decoded_into_outcome_arrays(self):
        """Variant: a returned QuantumArray [0, 1] is decoded into an OutcomeArray key of the same shape."""

        # Arrange
        @terminal_sampling
        def array_kernel():
            qa = QuantumArray(QuantumFloat(1), shape=(2,))
            x(qa[1])
            return qa

        # Act
        result = array_kernel()

        # Assert
        ((key, probability),) = result.items()
        assert key.tolist() == [0.0, 1.0]
        assert probability == 1.0
