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

"""Requirement-based tests for the shot fallback of backends without per-circuit shots (REQ-K-0146, REQ-K-0147).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/.
"""

import warnings

import pytest
from qiskit.providers.basic_provider import BasicSimulator

from qrisp import QuantumCircuit
from qrisp.interface import QiskitBackend, QrispSimulatorBackend


def _shots_per_circuit(job) -> list[int]:
    """Sum up the counts of each circuit, which gives the number of shots it was executed with."""
    return [sum(counts.values()) for counts in job.result().all_counts]


@pytest.fixture
def qiskit_backend() -> QiskitBackend:
    """QiskitBackend wrapping Qiskit's built-in BasicSimulator, whose SDK has no per-circuit shot counts."""
    return QiskitBackend(BasicSimulator())


@pytest.fixture
def flip_circuit() -> QuantumCircuit:
    """One qubit circuit that applies X and measures, so every shot yields the outcome '1'."""
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    return qc


class TestReqK0146ShotFallbackUsesMaximum:
    """REQ-K-0146: Backends without per-circuit shots execute a shot list with max(shots).

    Source: reference/Backend Interface/Abstract Backend Interface/generated/qrisp.interface.Backend.run_async.rst
    """

    def test_all_circuits_run_with_largest_shot_count(self, qiskit_backend, flip_circuit):
        """Normal case: for the shot list [10, 30] both circuits are executed with 30 shots."""
        # Arrange
        shots = [10, 30]

        # Act
        with pytest.warns(UserWarning):
            job = qiskit_backend.run_async([flip_circuit, flip_circuit], shots=shots)

        # Assert
        assert _shots_per_circuit(job) == [30, 30]

    def test_single_entry_shot_list(self, qiskit_backend, flip_circuit):
        """Edge case: for one circuit and the list [7], the maximum is the only entry 7."""
        # Arrange
        shots = [7]

        # Act
        with pytest.warns(UserWarning):
            job = qiskit_backend.run_async([flip_circuit], shots=shots)

        # Assert
        assert _shots_per_circuit(job) == [7]

    def test_shot_list_with_wrong_length_raises(self, qiskit_backend, flip_circuit):
        """Error case: one shot count for two circuits is rejected before any fallback is applied."""
        # Arrange
        shots = [10]

        # Act / Assert
        with pytest.raises(ValueError, match="provide exactly one value per circuit"):
            qiskit_backend.run_async([flip_circuit, flip_circuit], shots=shots)

    def test_backend_with_native_support_keeps_individual_shots(self, flip_circuit):
        """Variant: the Qrisp simulator supports per-circuit shots, so [10, 20] is executed as given."""
        # Arrange
        backend = QrispSimulatorBackend()

        # Act
        job = backend.run_async([flip_circuit, flip_circuit], shots=[10, 20])

        # Assert
        assert _shots_per_circuit(job) == [10, 20]


class TestReqK0147ShotFallbackWarns:
    """REQ-K-0147: Backends without per-circuit shots emit a UserWarning when the fallback is used.

    Source: reference/Backend Interface/Abstract Backend Interface/generated/qrisp.interface.Backend.run_async.rst
    """

    def test_shot_list_triggers_user_warning(self, qiskit_backend, flip_circuit):
        """Normal case: a shot list leads to a UserWarning that names the used maximum."""
        # Arrange
        shots = [10, 30]

        # Act / Assert
        with pytest.warns(UserWarning, match=r"does not support per-circuit shot counts.*max\(shots\)=30"):
            qiskit_backend.run_async([flip_circuit, flip_circuit], shots=shots)

    def test_shot_list_with_equal_values_still_warns(self, qiskit_backend, flip_circuit):
        """Edge case: even for [25, 25], where the fallback changes nothing, the warning is emitted."""
        # Arrange
        shots = [25, 25]

        # Act / Assert
        with pytest.warns(UserWarning, match="does not support per-circuit shot counts"):
            qiskit_backend.run_async([flip_circuit, flip_circuit], shots=shots)

    def test_single_shot_count_does_not_warn(self, qiskit_backend, flip_circuit):
        """Counter case: with one shot count for all circuits no fallback is needed and nothing is warned."""
        # Arrange
        shots = 20

        # Act
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            job = qiskit_backend.run_async([flip_circuit, flip_circuit], shots=shots)

        # Assert
        assert _shots_per_circuit(job) == [20, 20]

    def test_backend_with_native_support_does_not_warn(self, flip_circuit):
        """Variant: the Qrisp simulator supports per-circuit shots, so a shot list causes no warning."""
        # Arrange
        backend = QrispSimulatorBackend()

        # Act
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            job = backend.run_async([flip_circuit, flip_circuit], shots=[10, 20])

        # Assert
        assert _shots_per_circuit(job) == [10, 20]
