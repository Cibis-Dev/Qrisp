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

"""Requirement-based tests for JobStatus and the Job interface (REQ-K-0148 to REQ-K-0240).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.
"""

import pytest
from qiskit.providers.basic_provider import BasicSimulator

from qrisp import QuantumCircuit
from qrisp.interface import (
    JobCancelledError,
    JobFailureError,
    JobResult,
    JobStatus,
    QiskitBackend,
    QiskitJob,
    QrispSimulatorBackend,
    QrispSimulatorJob,
)


class _StubQiskitJob:
    """Stands in for a job of a remote Qiskit provider whose status can be controlled by the test."""

    def __init__(self, statuses=("RUNNING",), job_id="stub-job", cancellable=True):
        self._statuses = list(statuses)
        self._job_id = job_id
        self._cancellable = cancellable

    def job_id(self):
        if self._job_id is None:
            raise RuntimeError("provider assigned no identifier")
        return self._job_id

    def status(self):
        return self._statuses[0] if len(self._statuses) == 1 else self._statuses.pop(0)

    def cancel(self):
        if not self._cancellable:
            raise RuntimeError("provider does not support cancellation")
        self._statuses = ["CANCELLED"]

    def result(self, timeout=None):
        raise RuntimeError("no result available")


@pytest.fixture
def simulator_backend() -> QrispSimulatorBackend:
    """Built-in Qrisp simulator, which executes circuits synchronously."""
    return QrispSimulatorBackend()


@pytest.fixture
def qiskit_backend() -> QiskitBackend:
    """QiskitBackend wrapping Qiskit's built-in BasicSimulator, which runs offline without extra packages."""
    return QiskitBackend(BasicSimulator())


@pytest.fixture
def flip_circuit() -> QuantumCircuit:
    """One qubit circuit that applies X and measures, so every shot yields the outcome '1'."""
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    return qc


class TestReqK0239JobStates:
    """REQ-K-0239: The system provides the job states INITIALIZING, QUEUED, RUNNING, DONE, CANCELLED and ERROR.

    Source: reference/Backend Interface/Abstract Backend Interface/JobStatus.rst
    """

    def test_all_documented_states_exist_in_lifecycle_order(self):
        """Normal case: JobStatus contains the six documented states in their lifecycle order."""
        # Arrange / Act
        names = [state.name for state in JobStatus]

        # Assert
        assert names == ["INITIALIZING", "QUEUED", "RUNNING", "DONE", "CANCELLED", "ERROR"]

    def test_there_are_exactly_six_states(self):
        """Edge case: besides the six documented states there is no further state."""
        # Arrange / Act
        number_of_states = len(JobStatus)

        # Assert
        assert number_of_states == 6

    def test_unknown_state_name_is_rejected(self):
        """Error case: a state that is not documented, such as 'finished', cannot be created."""
        # Arrange
        unknown = "finished"

        # Act / Assert
        with pytest.raises(ValueError, match="'finished' is not a valid JobStatus"):
            JobStatus(unknown)

    def test_states_compare_equal_to_their_lowercase_names(self):
        """Variant: as a string enumeration, every state equals its lower case name, e.g. 'done'."""
        # Arrange / Act
        values = {state: str(state) for state in JobStatus}

        # Assert
        assert all(value == state.name.lower() for state, value in values.items())
        assert JobStatus.DONE == "done"


class TestReqK0240FinalStates:
    """REQ-K-0240: The system provides a method that identifies terminal job states.

    Source: reference/Backend Interface/Abstract Backend Interface/JobStatus.rst
    """

    def test_final_states_are_done_cancelled_and_error(self):
        """Normal case: final_states returns DONE, CANCELLED and ERROR."""
        # Arrange / Act
        final_states = JobStatus.final_states()

        # Assert
        assert final_states == (JobStatus.DONE, JobStatus.CANCELLED, JobStatus.ERROR)

    def test_final_and_non_final_states_split_all_states(self):
        """Edge case: every state is either terminal or not, INITIALIZING, QUEUED and RUNNING are not terminal."""
        # Arrange
        final_states = set(JobStatus.final_states())

        # Act
        non_final_states = set(JobStatus) - final_states

        # Assert
        assert non_final_states == {JobStatus.INITIALIZING, JobStatus.QUEUED, JobStatus.RUNNING}

    def test_finished_job_is_in_final_state(self, simulator_backend, flip_circuit):
        """Variant: a job of the synchronous simulator is in a final state right after submission."""
        # Arrange
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Act
        in_final_state = job.in_final_state()

        # Assert
        assert in_final_state

    def test_running_job_is_not_in_final_state(self, qiskit_backend):
        """Variant: a job that is still running on the provider is not in a final state."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["RUNNING"]), num_circuits=1)

        # Act
        in_final_state = job.in_final_state()

        # Assert
        assert not in_final_state


class TestReqK0236JobId:
    """REQ-K-0236: The job interface provides a property for the job ID.

    Source: reference/Backend Interface/Abstract Backend Interface/Job.rst
    """

    def test_job_id_is_taken_from_provider(self, qiskit_backend):
        """Normal case: a QiskitJob exposes the identifier the provider assigned."""
        # Arrange
        provider_job = _StubQiskitJob(job_id="provider-42")

        # Act
        job = QiskitJob(qiskit_backend, provider_job, num_circuits=1)

        # Assert
        assert job.job_id == "provider-42"

    def test_job_id_is_none_if_provider_assigns_none(self, qiskit_backend):
        """Edge case: as documented, the job ID is None if no identifier has been assigned."""
        # Arrange
        provider_job = _StubQiskitJob(job_id=None)

        # Act
        job = QiskitJob(qiskit_backend, provider_job, num_circuits=1)

        # Assert
        assert job.job_id is None

    def test_job_id_is_read_only(self, qiskit_backend, flip_circuit):
        """Error case: the job ID is a property without setter and cannot be overwritten."""
        # Arrange
        job = qiskit_backend.run_async(flip_circuit, shots=10)

        # Act / Assert
        with pytest.raises(AttributeError, match="has no setter"):
            job.job_id = "manipulated"

    def test_each_submission_gets_its_own_job_id(self, qiskit_backend, flip_circuit):
        """Variant: two submissions to the same Qiskit backend yield two different job IDs."""
        # Arrange / Act
        first = qiskit_backend.run_async(flip_circuit, shots=10)
        second = qiskit_backend.run_async(flip_circuit, shots=10)

        # Assert
        assert first.job_id is not None
        assert first.job_id != second.job_id

    @pytest.mark.xfail(
        reason=(
            "Job documents that the concrete subclass is responsible for assigning a job ID if none is given, "
            "but QrispSimulatorJob never assigns one, so job_id stays None."
        ),
        strict=True,
    )
    def test_simulator_job_is_assigned_a_job_id(self, simulator_backend, flip_circuit):
        """Finding: as required by the Job base class, the built-in simulator assigns a job ID."""
        # Arrange / Act
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Assert
        assert job.job_id is not None


class TestReqK0237JobBackend:
    """REQ-K-0237: The job interface provides a property for the backend.

    Source: reference/Backend Interface/Abstract Backend Interface/Job.rst
    """

    def test_job_references_creating_backend(self, simulator_backend, flip_circuit):
        """Normal case: a job knows the backend that created it."""
        # Arrange / Act
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Assert
        assert job.backend is simulator_backend

    def test_qiskit_job_references_qrisp_wrapper(self, qiskit_backend, flip_circuit):
        """Edge case: a QiskitJob references the Qrisp QiskitBackend, not the wrapped Qiskit simulator."""
        # Arrange / Act
        job = qiskit_backend.run_async(flip_circuit, shots=10)

        # Assert
        assert job.backend is qiskit_backend
        assert job.backend is not qiskit_backend.backend

    def test_backend_is_read_only(self, simulator_backend, flip_circuit):
        """Error case: the backend is a property without setter and cannot be overwritten."""
        # Arrange
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Act / Assert
        with pytest.raises(AttributeError, match="has no setter"):
            job.backend = QrispSimulatorBackend()

    def test_jobs_of_different_backends_reference_their_own_backend(self, flip_circuit):
        """Variant: jobs of two separate backend instances each reference their own backend."""
        # Arrange
        first_backend = QrispSimulatorBackend()
        second_backend = QrispSimulatorBackend()

        # Act
        first_job = first_backend.run_async(flip_circuit, shots=10)
        second_job = second_backend.run_async(flip_circuit, shots=10)

        # Assert
        assert first_job.backend is first_backend
        assert second_job.backend is second_backend


class TestReqK0238LastKnownStatusProperty:
    """REQ-K-0238: The job interface provides a property for the last known status.

    Source: reference/Backend Interface/Abstract Backend Interface/Job.rst
    """

    def test_last_known_status_of_finished_job(self, simulator_backend, flip_circuit):
        """Normal case: the last known status of a finished simulator job is DONE."""
        # Arrange / Act
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Assert
        assert isinstance(job.last_known_status, JobStatus)
        assert job.last_known_status == JobStatus.DONE

    def test_last_known_status_is_cached_without_live_query(self, qiskit_backend, flip_circuit):
        """Edge case: reading the property shows the cached QUEUED, although the provider job is already done."""
        # Arrange
        job = qiskit_backend.run_async(flip_circuit, shots=10)

        # Act
        cached = job.last_known_status

        # Assert
        assert cached == JobStatus.QUEUED

    def test_last_known_status_is_read_only(self, simulator_backend, flip_circuit):
        """Error case: the last known status is a property without setter and cannot be overwritten."""
        # Arrange
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Act / Assert
        with pytest.raises(AttributeError, match="has no setter"):
            job.last_known_status = JobStatus.ERROR

    def test_last_known_status_of_failed_job(self, simulator_backend):
        """Variant: a job whose execution fails ends with the last known status ERROR."""
        # Arrange
        invalid_circuit = object()

        # Act
        job = simulator_backend.run_async([invalid_circuit], shots=10)

        # Assert
        assert job.last_known_status == JobStatus.ERROR


class TestReqK0148LastKnownStatusInitial:
    """REQ-K-0148: last_known_status is initialised to INITIALIZING.

    Source: reference/Backend Interface/Abstract Backend Interface/generated/qrisp.interface.Job.last_known_status.rst
    """

    def test_new_simulator_job_starts_initializing(self, simulator_backend, flip_circuit):
        """Normal case: a simulator job that has not been submitted yet is INITIALIZING."""
        # Arrange / Act
        job = QrispSimulatorJob(simulator_backend, [flip_circuit], shots=10)

        # Assert
        assert job.last_known_status == JobStatus.INITIALIZING

    def test_submission_leaves_initializing(self, simulator_backend, flip_circuit):
        """Edge case: INITIALIZING only lasts until submission, afterwards the job has moved on."""
        # Arrange
        job = QrispSimulatorJob(simulator_backend, [flip_circuit], shots=10)

        # Act
        job.submit()

        # Assert
        assert job.last_known_status != JobStatus.INITIALIZING

    def test_new_qiskit_job_starts_initializing(self, qiskit_backend):
        """Variant: a job of another backend type starts in INITIALIZING as well."""
        # Arrange / Act
        job = QiskitJob(qiskit_backend, _StubQiskitJob(), num_circuits=1)

        # Assert
        assert job.last_known_status == JobStatus.INITIALIZING

    def test_run_async_never_returns_initializing_job(self, simulator_backend, qiskit_backend, flip_circuit):
        """Variant: as documented for run_async, a returned job has already left INITIALIZING."""
        # Arrange / Act
        jobs = [backend.run_async(flip_circuit, shots=10) for backend in (simulator_backend, qiskit_backend)]

        # Assert
        assert all(job.last_known_status != JobStatus.INITIALIZING for job in jobs)


class TestReqK0149LastKnownStatusUpdated:
    """REQ-K-0149: last_known_status is updated by calls to status, result or refresh.

    Source: reference/Backend Interface/Abstract Backend Interface/generated/qrisp.interface.Job.last_known_status.rst
    """

    def test_status_updates_last_known_status(self, qiskit_backend, flip_circuit):
        """Normal case: the cached QUEUED becomes DONE once status queries the finished provider job."""
        # Arrange
        job = qiskit_backend.run_async(flip_circuit, shots=10)
        before = job.last_known_status

        # Act
        job.status()

        # Assert
        assert before == JobStatus.QUEUED
        assert job.last_known_status == JobStatus.DONE

    def test_terminal_status_is_not_changed_by_later_queries(self, qiskit_backend):
        """Edge case: once DONE has been observed, a later different provider answer does not change it."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["DONE", "RUNNING"]), num_circuits=1)
        job.status()

        # Act
        job.status()

        # Assert
        assert job.last_known_status == JobStatus.DONE

    def test_result_updates_last_known_status(self, qiskit_backend, flip_circuit):
        """Variant: retrieving the result updates the cached status to DONE."""
        # Arrange
        job = qiskit_backend.run_async(flip_circuit, shots=10)

        # Act
        job.result()

        # Assert
        assert job.last_known_status == JobStatus.DONE

    def test_refresh_updates_and_returns_current_status(self, qiskit_backend, flip_circuit):
        """Variant: refresh updates the cached status and returns the same value."""
        # Arrange
        job = qiskit_backend.run_async(flip_circuit, shots=10)

        # Act
        refreshed = job.refresh()

        # Assert
        assert refreshed == JobStatus.DONE
        assert job.last_known_status == refreshed


class TestReqK0235StatusMethod:
    """REQ-K-0235: The job interface provides a method to query the status.

    Source: reference/Backend Interface/Abstract Backend Interface/Job.rst
    """

    def test_status_of_finished_simulator_job(self, simulator_backend, flip_circuit):
        """Normal case: a finished simulator job reports DONE."""
        # Arrange
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Act
        status = job.status()

        # Assert
        assert status == JobStatus.DONE

    def test_status_helpers_of_running_job(self, qiskit_backend):
        """Edge case: for a job between submission and end, running is true and done is false."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["RUNNING"]), num_circuits=1)

        # Act
        status = job.status()

        # Assert
        assert status == JobStatus.RUNNING
        assert job.running()
        assert not job.done()

    def test_status_of_failed_job(self, simulator_backend):
        """Error case: a job whose execution fails reports ERROR and is not done."""
        # Arrange
        job = simulator_backend.run_async([object()], shots=10)

        # Act
        status = job.status()

        # Assert
        assert status == JobStatus.ERROR
        assert not job.done()

    def test_status_of_qiskit_job(self, qiskit_backend, flip_circuit):
        """Variant: a job on the Qiskit backend reports DONE after the provider finished."""
        # Arrange
        job = qiskit_backend.run_async(flip_circuit, shots=10)

        # Act
        status = job.status()

        # Assert
        assert status == JobStatus.DONE


class TestReqK0233ResultMethod:
    """REQ-K-0233: The job interface provides a method to retrieve the result.

    Source: reference/Backend Interface/Abstract Backend Interface/Job.rst
    """

    def test_result_contains_counts_of_all_shots(self, simulator_backend, flip_circuit):
        """Normal case: 100 shots of the X circuit all yield the outcome '1'."""
        # Arrange
        job = simulator_backend.run_async(flip_circuit, shots=100)

        # Act
        result = job.result()

        # Assert
        assert isinstance(result, JobResult)
        assert result.get_counts() == {"1": 100}

    def test_result_of_several_circuits(self, simulator_backend, flip_circuit):
        """Edge case: one job with two circuits returns one set of counts per circuit."""
        # Arrange
        job = simulator_backend.run_async([flip_circuit, flip_circuit], shots=10)

        # Act
        result = job.result()

        # Assert
        assert result.num_circuits == 2
        assert result.get_counts(1) == {"1": 10}

    def test_result_of_failed_job_raises(self, simulator_backend):
        """Error case: the result of a failed job raises JobFailureError."""
        # Arrange
        job = simulator_backend.run_async([object()], shots=10)

        # Act / Assert
        with pytest.raises(JobFailureError, match="failed"):
            job.result()

    def test_result_of_cancelled_job_raises(self, qiskit_backend):
        """Variant: the result of a cancelled job raises JobCancelledError."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["RUNNING"]), num_circuits=1)
        job.cancel()

        # Act / Assert
        with pytest.raises(JobCancelledError, match="was cancelled"):
            job.result()


class TestReqK0234CancelMethod:
    """REQ-K-0234: The job interface provides a method to cancel a job.

    Source: reference/Backend Interface/Abstract Backend Interface/Job.rst
    """

    def test_cancel_running_job(self, qiskit_backend):
        """Normal case: cancelling a running job returns True and the job ends up CANCELLED."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["RUNNING"]), num_circuits=1)

        # Act
        accepted = job.cancel()

        # Assert
        assert accepted
        assert job.status() == JobStatus.CANCELLED

    def test_cancel_finished_job_returns_false(self, simulator_backend, flip_circuit):
        """Edge case: as documented, a job that already reached a terminal state cannot be cancelled."""
        # Arrange
        job = simulator_backend.run_async(flip_circuit, shots=10)

        # Act
        accepted = job.cancel()

        # Assert
        assert not accepted
        assert job.status() == JobStatus.DONE

    def test_cancel_unsupported_by_provider_returns_false(self, qiskit_backend):
        """Error case: if the provider rejects the cancellation, cancel returns False instead of raising."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["RUNNING"], cancellable=False), num_circuits=1)

        # Act
        accepted = job.cancel()

        # Assert
        assert not accepted
        assert job.status() == JobStatus.RUNNING

    def test_cancelled_helper_after_cancel(self, qiskit_backend):
        """Variant: after a successful cancel, the helper method cancelled reports True."""
        # Arrange
        job = QiskitJob(qiskit_backend, _StubQiskitJob(statuses=["RUNNING"]), num_circuits=1)

        # Act
        job.cancel()

        # Assert
        assert job.cancelled()
