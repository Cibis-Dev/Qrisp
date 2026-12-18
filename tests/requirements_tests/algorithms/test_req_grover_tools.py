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

"""Requirement-based tests for the Grover tools tag_state and diffuser (REQ-K-0119).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/.
"""

import numpy as np
import pytest

from qrisp import QuantumFloat, h
from qrisp.algorithms.grover import diffuser, tag_state


def _uniform_float(size: int = 2) -> QuantumFloat:
    qf = QuantumFloat(size)
    h(qf)
    return qf


class TestReqK0119GroverTools:
    """REQ-K-0119: The system provides an implementation of the Grover tools.

    Source: reference/Primitives/index.rst, reference/Jasp/Ported Features.rst
    """

    def test_tag_state_flips_sign_of_tagged_value(self):
        """Normal case: tagging 2 in a uniform superposition of 0 to 3 flips only the sign of 2."""
        # Arrange
        qf = _uniform_float()

        # Act
        tag_state({qf: 2})

        # Assert
        amplitude = qf.qs.statevector("function")
        amplitudes = [float(np.real(amplitude({qf: i}))) for i in range(4)]
        assert amplitudes == pytest.approx([0.5, 0.5, -0.5, 0.5], abs=1e-6)

    def test_diffuser_keeps_uniform_superposition(self):
        """Edge case: the diffuser reflects about the uniform state, so the uniform state itself stays as it is."""
        # Arrange
        qf = _uniform_float()

        # Act
        diffuser(qf)

        # Assert
        assert dict(qf.get_measurement()) == pytest.approx({i: 0.25 for i in range(4)})

    def test_tagging_value_outside_type_range_raises(self):
        """Error case: the value 7 cannot be tagged on a QuantumFloat with 2 qubits."""
        # Arrange
        qf = _uniform_float()

        # Act / Assert
        with pytest.raises(ValueError, match="Not enough qubits to encode value 7"):
            tag_state({qf: 7})

    def test_one_grover_iteration_finds_solution_among_four(self):
        """Variant: for 4 candidates one tag plus diffuser step yields the solution 2 with certainty."""
        # Arrange
        qf = _uniform_float()

        # Act
        tag_state({qf: 2})
        diffuser(qf)

        # Assert
        assert qf.get_measurement() == {2: 1.0}
