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

"""Requirement-based tests for BatchedBackend (REQ-K-0172 to REQ-K-0174).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import pytest

from qrisp import QuantumCircuit, QuantumFloat, h
from qrisp.interface import BatchedBackend, QrispSimulatorBackend


class _CountingBackend(QrispSimulatorBackend):
    """Simulator that records every run_async call, as in the BatchedBackend documentation."""

    def __init__(self, max_circuits=None, failure=None):
        super().__init__()
        self.run_async_calls: list[tuple[int, int | list[int] | None]] = []
        self._max_circuits = max_circuits
        self._failure = failure

    @property
    def max_circuits(self):
        return self._max_circuits

    def run_async(self, circuits, shots=None):
        self.run_async_calls.append((1 if isinstance(circuits, QuantumCircuit) else len(circuits), shots))
        if self._failure is not None:
            raise self._failure
        return super().run_async(circuits, shots)


def _documented_variables() -> list[QuantumFloat]:
    """QuantumFloats of the documentation example, holding 2, 5 and a superposition of 0 and 1."""
    qf1 = QuantumFloat(3)
    qf1[:] = 2
    qf2 = QuantumFloat(3)
    qf2[:] = 5
    qf3 = QuantumFloat(3)
    h(qf3[0])
    return [qf1, qf2, qf3]


def _flip_circuit() -> QuantumCircuit:
    """One qubit circuit that applies X and measures, so every shot yields the outcome '1'."""
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    return qc


class TestReqK0172CollectsMeasurements:
    """REQ-K-0172: A BatchedBackend collects circuits triggered by get_measurement instead of submitting each one.

    Source: reference/Backend Interface/index.rst
    """

    def test_measurements_are_collected_without_submission(self):
        """Normal case: as documented, three get_measurement calls submit nothing and queue three circuits."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()

        # Act
        for qf in _documented_variables():
            qf.get_measurement(backend=batched)

        # Assert
        assert isinstance(batched, BatchedBackend)
        assert backend.run_async_calls == []
        assert batched.pending_count == 3

    def test_single_measurement_is_collected(self):
        """Edge case: a single get_measurement is queued as well instead of being submitted directly."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()
        qf = QuantumFloat(3)
        qf[:] = 4

        # Act
        qf.get_measurement(backend=batched)

        # Assert
        assert backend.run_async_calls == []
        assert batched.pending_count == 1

    def test_reading_collected_result_before_dispatch_raises(self):
        """Error case: a collected result is still empty, reading it raises RuntimeError."""
        # Arrange
        batched = _CountingBackend().batched()
        qf = QuantumFloat(3)
        qf[:] = 4
        result = qf.get_measurement(backend=batched)

        # Act / Assert
        with pytest.raises(RuntimeError, match="not yet populated. Call dispatch"):
            dict(result)

    def test_unbatched_backend_submits_each_measurement(self):
        """Variant: as documented, the same three measurements on the plain backend cause three submissions."""
        # Arrange
        backend = _CountingBackend()

        # Act
        for qf in _documented_variables():
            qf.get_measurement(backend=backend)

        # Assert
        assert backend.run_async_calls == [(1, None), (1, None), (1, None)]


class TestReqK0173CollectsUntilDispatch:
    """REQ-K-0173: A BatchedBackend collects circuits until dispatch is called explicitly.

    Source: reference/Backend Interface/index.rst
    """

    def test_dispatch_populates_all_results(self):
        """Normal case: after dispatch the three documented results are {2: 1.0}, {5: 1.0} and {0: 0.5, 1: 0.5}."""
        # Arrange
        batched = _CountingBackend().batched()
        results = [qf.get_measurement(backend=batched) for qf in _documented_variables()]

        # Act
        batched.dispatch()

        # Assert
        assert dict(results[0]) == {2: 1.0}
        assert dict(results[1]) == {5: 1.0}
        assert dict(results[2]) == pytest.approx({0: 0.5, 1: 0.5})

    def test_dispatch_without_collected_circuits_submits_nothing(self):
        """Edge case: dispatch on an empty queue does not call the wrapped backend."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()

        # Act
        batched.dispatch()

        # Assert
        assert backend.run_async_calls == []

    def test_cleared_circuits_are_never_submitted(self):
        """Error case: after clear the collected circuits are discarded and their results stay unreadable."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()
        qf = QuantumFloat(3)
        qf[:] = 4
        result = qf.get_measurement(backend=batched)
        batched.clear()

        # Act
        batched.dispatch()

        # Assert
        assert backend.run_async_calls == []
        with pytest.raises(RuntimeError, match="not yet populated"):
            dict(result)

    def test_collection_starts_again_after_dispatch(self):
        """Variant: after a dispatch the queue is empty and new measurements wait for the next dispatch."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()
        first, second, third = _documented_variables()
        first.get_measurement(backend=batched)
        batched.dispatch()

        # Act
        second.get_measurement(backend=batched)
        third.get_measurement(backend=batched)

        # Assert
        assert batched.pending_count == 2
        assert backend.run_async_calls == [(1, None)]


class TestReqK0174SingleSubmission:
    """REQ-K-0174: A BatchedBackend submits all collected circuits in a single run_async call on dispatch.

    Source: reference/Backend Interface/index.rst
    """

    def test_dispatch_submits_all_circuits_in_one_call(self):
        """Normal case: as documented, three collected circuits are submitted in exactly one call."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()
        for qf in _documented_variables():
            qf.get_measurement(backend=batched)

        # Act
        batched.dispatch()

        # Assert
        assert backend.run_async_calls == [(3, None)]

    def test_circuit_limit_splits_batch_with_warning(self):
        """Edge case: as documented, a backend limit of 2 circuits per job splits 3 circuits into 2 calls."""
        # Arrange
        backend = _CountingBackend(max_circuits=2)
        batched = backend.batched()
        for qf in _documented_variables():
            qf.get_measurement(backend=batched)

        # Act
        with pytest.warns(UserWarning, match="Splitting into 2 jobs automatically"):
            batched.dispatch()

        # Assert
        assert backend.run_async_calls == [(2, None), (1, None)]

    def test_backend_failure_is_raised_and_stored_in_results(self):
        """Error case: if the single submission fails, dispatch re-raises and every result carries the error."""
        # Arrange
        backend = _CountingBackend(failure=ConnectionError("hardware not reachable"))
        batched = backend.batched()
        results = [qf.get_measurement(backend=batched) for qf in _documented_variables()]

        # Act
        with pytest.raises(ConnectionError, match="hardware not reachable"):
            batched.dispatch()

        # Assert
        assert len(backend.run_async_calls) == 1
        with pytest.raises(ConnectionError, match="hardware not reachable"):
            dict(results[0])

    def test_different_shot_counts_are_still_submitted_in_one_call(self):
        """Variant: circuits with 10 and 20 shots are submitted together with the shot list [10, 20]."""
        # Arrange
        backend = _CountingBackend()
        batched = backend.batched()
        first = batched.run(_flip_circuit(), shots=10)
        second = batched.run(_flip_circuit(), shots=20)

        # Act
        batched.dispatch()

        # Assert
        assert backend.run_async_calls == [(2, [10, 20])]
        assert dict(first) == {"1": 10}
        assert dict(second) == {"1": 20}
