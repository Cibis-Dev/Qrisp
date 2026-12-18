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

"""Requirement-based tests for the QIRO MaxClique replacement routine (REQ-K-0217 to REQ-K-0220).

"Source" in a class docstring names the documentation page the requirement was derived from, relative to
documentation/source/. "As documented" in a test refers to that page or to the docstring of the tested
function or class.

The routine gets handmade measurement results instead of the results of a QAOA run. Character i of a bitstring is
the value of vertex i. The QIRO tutorial (general/tutorial/QIROtutorial.ipynb) defines the correlation matrix M by
M_ii = <Z_i> and M_ij = <Z_i Z_j>, where Z is +1 for the value 0 and -1 for the value 1. The name of a list tells
which vertex or edge of the graph has the entry of M with the largest absolute value: VERTEX_1_ALWAYS_ONE gives
M_11 = -1, EDGE_12_EQUAL gives M_12 = +1 and EDGE_23_OPPOSITE gives M_23 = -1. Only in EDGE_12_BOTH_ZERO vertices 1
and 2 reach the same absolute value as their edge. The code checks edges first and therefore picks the edge.
"""

import networkx as nx
import pytest

from qrisp.algorithms.qiro import create_max_clique_replacement_routine

VERTEX_1_ALWAYS_ONE = ["01000", "11000", "01100", "01010", "01001", "11110", "01111", "11101"]
VERTEX_1_ALWAYS_ZERO = ["00000", "10000", "00100", "00010", "00001", "10110", "00111", "10101"]
VERTEX_0_ALWAYS_ONE_K4 = ["1000", "1100", "1010", "1001", "1111", "1110", "1101", "1011"]
EDGE_12_EQUAL = ["01100", "00000", "11101", "10010"]
EDGE_12_BOTH_ZERO = ["00000", "10011", "00001", "10010"]
EDGE_01_EQUAL_K4 = ["1100", "0000", "1110", "0001"]
EDGE_23_OPPOSITE = ["00100", "00010", "10101", "01010"]
EDGE_13_OPPOSITE = ["01000", "00010", "11101", "10011"]
EDGE_13_OPPOSITE_NO_ISOLATED = ["0100", "0001", "1100", "1011"]
ALL_CORRELATIONS_ZERO = [format(i, "05b") for i in range(32)]


def _graph():
    """Triangle of the vertices 1, 2 and 3, with vertex 0 attached to vertex 1 and the isolated vertex 4."""
    graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 3)])
    graph.add_node(4)
    return graph


def _result(bitstrings):
    """Turn bitstrings into a measurement result in which all of them are equally likely."""
    return {bits: 1 / len(bitstrings) for bits in bitstrings}


def _replace(graph, bitstrings, solutions=None, exclusions=None):
    """Run the replacement routine on a measurement result made of the given bitstrings."""
    solutions = [] if solutions is None else solutions
    exclusions = [] if exclusions is None else exclusions
    return create_max_clique_replacement_routine(_result(bitstrings), [graph, solutions, exclusions])


def _single_correlation(bitstrings, vertex):
    """Calculate M_ii = <Z_i>, which is +1 for a vertex always measured as 0 and -1 for one always measured as 1."""
    return sum(p * (-1) ** int(bits[vertex]) for bits, p in _result(bitstrings).items())


class TestReqK0217MaxCliqueAddVertex:
    """REQ-K-0217: For a maximal M_ii >= 0 the routine adds vertex i to the clique and removes unconnected vertices.

    Source: reference/Algorithms/qiro/implementations/QIROMaxClique.rst
    """

    def test_vertex_joins_clique_and_unconnected_vertex_is_removed(self):
        """Normal case: vertex 1, always measured as 1, joins the clique and the isolated vertex 4 is removed."""
        # Act
        new_graph, solutions, _, exclusions = _replace(_graph(), VERTEX_1_ALWAYS_ONE)

        # Assert
        assert solutions == [1]
        assert sorted(new_graph.nodes()) == [0, 1, 2, 3]
        assert exclusions == [4]

    def test_all_correlations_zero_change_nothing(self):
        """Edge case: if every correlation is 0, no entry is chosen, nothing changes and the sign is 0."""
        # Act
        new_graph, solutions, sign, exclusions = _replace(_graph(), ALL_CORRELATIONS_ZERO)

        # Assert
        assert sorted(new_graph.nodes()) == [0, 1, 2, 3, 4]
        assert (solutions, sign, exclusions) == ([], 0, [])

    def test_vertex_connected_to_all_removes_nothing(self):
        """Variant: in a complete graph of 4 vertices vertex 0 joins the clique and no vertex has to be removed."""
        # Act
        new_graph, solutions, _, exclusions = _replace(nx.complete_graph(4), VERTEX_0_ALWAYS_ONE_K4)

        # Assert
        assert solutions == [0]
        assert exclusions == []
        assert new_graph.number_of_nodes() == 4

    def test_original_graph_is_not_changed(self):
        """Variant: the routine works on a copy, the graph passed in still has all five vertices."""
        # Arrange
        graph = _graph()

        # Act
        new_graph, _, _, _ = _replace(graph, VERTEX_1_ALWAYS_ONE)

        # Assert
        assert new_graph is not graph
        assert sorted(graph.nodes()) == [0, 1, 2, 3, 4]

    @pytest.mark.xfail(
        reason=(
            "The QIRO tutorial defines M_ii = <Z_i>, which is +1 for a vertex always measured as 0. "
            "The code adds a vertex only for a negative sign and removes it for a positive sign, "
            "so the documented rule 'M_ii >= 0 adds vertex i' is inverted."
        ),
        strict=True,
    )
    def test_documented_sign_convention(self):
        """Finding: with M_11 = <Z_1> = +1 the doc says vertex 1 joins the clique, but the code removes it."""
        # Act
        new_graph, solutions, _, _ = _replace(_graph(), VERTEX_1_ALWAYS_ZERO)

        # Assert
        assert _single_correlation(VERTEX_1_ALWAYS_ZERO, 1) == pytest.approx(1.0)
        assert solutions == [1]
        assert 1 in new_graph.nodes()


class TestReqK0218MaxCliqueRemoveVertex:
    """REQ-K-0218: For a maximal M_ii < 0 the MaxClique replacement routine removes vertex i.

    Source: reference/Algorithms/qiro/implementations/QIROMaxClique.rst
    """

    def test_vertex_is_removed(self):
        """Normal case: vertex 1, measured as 0 in every sample, is removed and recorded as excluded."""
        # Act
        new_graph, solutions, _, exclusions = _replace(_graph(), VERTEX_1_ALWAYS_ZERO)

        # Assert
        assert sorted(new_graph.nodes()) == [0, 2, 3, 4]
        assert (solutions, exclusions) == ([], [1])

    def test_edges_of_removed_vertex_disappear(self):
        """Edge case: removing the central vertex 1 also deletes its three edges, only the edge 2-3 is left."""
        # Act
        new_graph, _, _, _ = _replace(_graph(), VERTEX_1_ALWAYS_ZERO)

        # Assert
        assert list(new_graph.edges()) == [(2, 3)]

    def test_exclusions_of_earlier_steps_are_extended(self):
        """Variant: the exclusion list from earlier recursion steps is extended in place by the removed vertex."""
        # Arrange
        exclusions = [5]

        # Act
        _, _, _, returned = _replace(_graph(), VERTEX_1_ALWAYS_ZERO, exclusions=exclusions)

        # Assert
        assert returned is exclusions
        assert exclusions == [5, 1]

    @pytest.mark.xfail(
        reason=(
            "With M_ii = <Z_i> as defined in the QIRO tutorial, a vertex always measured as 1 has M_ii = -1. "
            "The documented rule says remove it, but the code adds it to the clique (sign convention inverted)."
        ),
        strict=True,
    )
    def test_documented_sign_convention(self):
        """Finding: with M_11 = <Z_1> = -1 the doc says vertex 1 is removed, but the code adds it to the clique."""
        # Act
        new_graph, _, _, _ = _replace(_graph(), VERTEX_1_ALWAYS_ONE)

        # Assert
        assert _single_correlation(VERTEX_1_ALWAYS_ONE, 1) == pytest.approx(-1.0)
        assert 1 not in new_graph.nodes()


class TestReqK0219MaxCliqueKeepBothVertices:
    """REQ-K-0219: For a maximal M_ij > 0 the routine adds i and j to the solution and removes unconnected vertices.

    Source: reference/Algorithms/qiro/implementations/QIROMaxClique.rst
    """

    def test_both_vertices_join_and_unconnected_vertex_is_removed(self):
        """Normal case: vertices 1 and 2 are always equal, both join the solution and isolated vertex 4 goes."""
        # Act
        new_graph, solutions, sign, _ = _replace(_graph(), EDGE_12_EQUAL)

        # Assert
        assert (solutions, sign) == ([1, 2], 1)
        assert 4 not in new_graph.nodes()
        assert 3 in new_graph.nodes()

    def test_complete_graph_removes_nothing(self):
        """Edge case: in a complete graph of 4 vertices both vertices join and nothing has to be removed."""
        # Act
        new_graph, solutions, _, exclusions = _replace(nx.complete_graph(4), EDGE_01_EQUAL_K4)

        # Assert
        assert solutions == [0, 1]
        assert exclusions == []
        assert new_graph.number_of_nodes() == 4

    def test_rule_only_looks_at_the_sign(self):
        """Variant: vertices 1 and 2 that are both always 0 are still added, the doc warns that this rule can fail."""
        # Act
        _, solutions, _, _ = _replace(_graph(), EDGE_12_BOTH_ZERO)

        # Assert
        assert solutions == [1, 2]

    @pytest.mark.xfail(
        reason=(
            "qiroMaxClique.py intersects the neighbours of max_item[0] with themselves instead of with "
            "the neighbours of max_item[1], so vertices connected only to i are not removed."
        ),
        strict=True,
    )
    def test_vertex_connected_to_only_one_of_them_is_removed(self):
        """Finding: vertex 0 is connected to 1 but not to 2, so it cannot join a clique with both and must go."""
        # Act
        new_graph, _, _, _ = _replace(_graph(), EDGE_12_EQUAL)

        # Assert
        assert sorted(new_graph.nodes()) == [1, 2, 3]


class TestReqK0220MaxCliqueRemoveVerticesUnconnectedToBoth:
    """REQ-K-0220: For a maximal M_ij < 0 the routine removes all vertices connected to neither i nor j.

    Source: reference/Algorithms/qiro/implementations/QIROMaxClique.rst
    """

    def test_vertices_connected_to_neither_are_removed(self):
        """Normal case: vertices 2 and 3 are always opposite, so vertices 0 and 4, connected to neither, are removed."""
        # Act
        new_graph, _, _, exclusions = _replace(_graph(), EDGE_23_OPPOSITE)

        # Assert
        assert sorted(new_graph.nodes()) == [1, 2, 3]
        assert exclusions == [0, 4]

    def test_nothing_removed_when_all_vertices_are_connected(self):
        """Edge case: without the isolated vertex every vertex touches 1 or 3, so nothing is removed."""
        # Arrange
        graph = _graph()
        graph.remove_node(4)

        # Act
        new_graph, _, _, exclusions = _replace(graph, EDGE_13_OPPOSITE_NO_ISOLATED)

        # Assert
        assert exclusions == []
        assert new_graph.number_of_nodes() == 4

    def test_vertex_connected_to_only_one_stays(self):
        """Variant: vertex 0 is connected only to 1, which is enough, so only the isolated vertex 4 is removed."""
        # Act
        new_graph, _, _, exclusions = _replace(_graph(), EDGE_13_OPPOSITE)

        # Assert
        assert sorted(new_graph.nodes()) == [0, 1, 2, 3]
        assert exclusions == [4]

    def test_neither_vertex_joins_the_solution(self):
        """Variant: only one of two opposite vertices can be in the clique, so neither is added and the sign is -1."""
        # Act
        _, solutions, sign, _ = _replace(_graph(), EDGE_23_OPPOSITE)

        # Assert
        assert (solutions, sign) == ([], -1)
