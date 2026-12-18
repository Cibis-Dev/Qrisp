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

"""Requirement-based tests for Quantum Switch Case, implemented as q_switch (REQ-K-0117).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import jax.numpy as jnp
import pytest

from qrisp import QuantumFloat, h, measure, multi_measurement, q_switch
from qrisp.jasp import jaspify

DOCUMENTED_QUANTUM_RESULT = {(0, 2): 0.25, (1, 3): 0.25, (2, 1): 0.25, (3, 1): 0.125, (3, 3): 0.125}


def _add_one(operand):
    operand += 1


def _add_two(operand):
    operand += 2


def _add_three(operand):
    operand += 3


def _do_nothing(operand):
    pass


def _superpose_second_qubit(operand):
    h(operand[1])


DOCUMENTED_BRANCHES = [_add_one, _add_two, _do_nothing, _superpose_second_qubit]


def _documented_quantum_switch(method="auto"):
    """Run the quantum index example of the q_switch documentation with the given method."""
    operand = QuantumFloat(4)
    operand[:] = 1
    index = QuantumFloat(2)
    h(index)
    q_switch(index, DOCUMENTED_BRANCHES, operand, method=method)
    return multi_measurement([index, operand])


class TestReqK0117QuantumSwitchCase:
    """REQ-K-0117: The system provides an implementation of Quantum Switch Case.

    Source: reference/Primitives/index.rst, reference/Jasp/Ported Features.rst
    """

    def test_quantum_index_executes_all_branches_in_superposition(self):
        """Normal case: as documented, an index in superposition applies each branch to its part of the state."""
        # Arrange / Act
        result = _documented_quantum_switch()

        # Assert
        assert dict(result) == pytest.approx(DOCUMENTED_QUANTUM_RESULT)

    def test_fixed_quantum_index_executes_one_branch(self):
        """Edge case: an index fixed to 1 applies only the second branch, so 1 + 2 = 3."""
        # Arrange
        operand = QuantumFloat(4)
        operand[:] = 1
        index = QuantumFloat(2)
        index[:] = 1

        # Act
        q_switch(index, DOCUMENTED_BRANCHES, operand)

        # Assert
        assert operand.get_measurement() == {3: 1.0}

    def test_unknown_method_raises(self):
        """Error case: as documented, only auto, sequential, parallel and tree are accepted."""
        # Arrange
        operand = QuantumFloat(4)
        index = QuantumFloat(2)

        # Act / Assert
        with pytest.raises(ValueError, match="Unknown `method`: 'magic'"):
            q_switch(index, DOCUMENTED_BRANCHES, operand, method="magic")

    def test_classical_index_selects_branch_like_jax_switch(self):
        """Variant: as documented, a measured classical index selects the branch that always leads to 3."""

        # Arrange
        @jaspify
        def main():
            branches = [_add_three, _add_two, _add_one, _do_nothing]
            operand = QuantumFloat(2)
            h(operand)
            index = jnp.int32(measure(operand))
            q_switch(index, branches, operand)
            return measure(operand)

        # Act
        results = [float(main()) for _ in range(5)]

        # Assert
        assert results == [3.0] * 5

    @pytest.mark.parametrize("method", ["sequential", "parallel", "tree"])
    def test_all_methods_give_documented_result(self, method):
        """Variant: the documented methods sequential, parallel and tree lead to the same result."""
        # Arrange / Act
        result = _documented_quantum_switch(method)

        # Assert
        assert dict(result) == pytest.approx(DOCUMENTED_QUANTUM_RESULT)
