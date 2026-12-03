from __future__ import annotations

import unittest

import numpy as np

from supplementary.scripts.structure_optimize_rarestfirst import (
    component_indices,
    optimize_fixed_roster_partition,
    validate_solution,
)


class StructureOptimizedRarestFirstTest(unittest.TestCase):
    def test_components_are_induced_by_tree_cuts(self) -> None:
        components = component_indices(
            node_count=4,
            edge_indices=[(0, 1), (1, 2), (1, 3)],
            cut_mask=(1 << 1),
        )
        self.assertEqual(components, ((0, 1, 3), (2,)))

    def test_fixed_roster_is_partitioned_and_assigned_injectively(self) -> None:
        nodes = ["__root__", "left", "right"]
        edges = [("__root__", "left"), ("__root__", "right")]
        experts = ["expert-left", "expert-right"]
        scores = np.asarray(
            [
                [0.1, 0.1],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        )
        solution = optimize_fixed_roster_partition(
            nodes=nodes,
            edges=edges,
            experts=experts,
            node_expert_scores=scores,
            node_weights=[1.0, 1.0, 1.0],
            target_k=2,
            beam_size=8,
        )
        validate_solution(
            nodes=nodes,
            edges=edges,
            source_roster=experts,
            target_k=2,
            solution=solution,
        )
        self.assertEqual(set(solution.owners), set(experts))
        owner_by_node = {
            node_id: owner
            for region, owner in zip(solution.regions, solution.owners)
            for node_id in region
        }
        self.assertEqual(owner_by_node["left"], "expert-left")
        self.assertEqual(owner_by_node["right"], "expert-right")

    def test_infeasible_large_roster_uses_best_subset(self) -> None:
        nodes = ["__root__", "topic"]
        edges = [("__root__", "topic")]
        experts = ["weak", "root", "topic"]
        scores = np.asarray(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        solution = optimize_fixed_roster_partition(
            nodes=nodes,
            edges=edges,
            experts=experts,
            node_expert_scores=scores,
            node_weights=[1.0, 1.0],
            target_k=2,
            beam_size=4,
        )
        validate_solution(
            nodes=nodes,
            edges=edges,
            source_roster=experts,
            target_k=2,
            solution=solution,
        )
        self.assertEqual(set(solution.owners), {"root", "topic"})


if __name__ == "__main__":
    unittest.main()
