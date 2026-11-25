"""Independent truth and corruption cases, not renderer self-comparisons."""

import unittest

from src.generator.circuit import construct, graph_truth, solve_tree


class CircuitTests(unittest.TestCase):
    def test_series_open_blocks_every_bulb(self):
        tree = ["series", ["bulb", "B1"], ["switch", "S1"], ["bulb", "B2"], ["switch", "S2"]]
        self.assertEqual(solve_tree(tree, {"S1"}), (False, set()))
        self.assertEqual(solve_tree(tree, {"S1", "S2"}), (True, {"B1", "B2"}))

    def test_parallel_live_branch_does_not_light_blocked_branch(self):
        tree = ["parallel", ["bulb", "B1"], ["series", ["switch", "S1"], ["bulb", "B2"]]]
        self.assertEqual(solve_tree(tree, set()), (True, {"B1"}))

    def test_one_terminal_reachability_is_insufficient(self):
        net = {"nodes": {n: [0, 0] for n in "pnabcd"}, "positive": "p", "negative": "n", "edges": [
            {"id": "B1", "kind": "bulb", "u": "p", "v": "n"},
            {"id": "w1", "kind": "wire", "u": "p", "v": "a"},
            {"id": "B2", "kind": "bulb", "u": "a", "v": "b"},
            {"id": "w2", "kind": "wire", "u": "b", "v": "c"},
            {"id": "w3", "kind": "wire", "u": "c", "v": "a"}]}
        self.assertEqual(graph_truth(net, set())[0], {"B1"})

    def test_short_circuit_detected(self):
        net = {"nodes": {"p": [0, 0], "n": [1, 0]}, "positive": "p", "negative": "n",
               "edges": [{"id": "w1", "kind": "wire", "u": "p", "v": "n"}]}
        self.assertTrue(graph_truth(net, set())[3])

    def test_population_boundaries(self):
        for index in [0, 1, 2499, 2500, 4999, 5000, 7499, 7500, 9999]:
            scene = construct(index)
            self.assertEqual(scene, construct(index))
            self.assertEqual(scene["negative"], index % 5 == 0)
            self.assertEqual(not scene["newly_lit_bulbs"], scene["negative"])
            self.assertNotIn(scene["action_switch"], scene["initial_closed_switches"])
            self.assertTrue(set(scene["initial_lit_bulbs"]) <= set(scene["final_lit_bulbs"]))
            self.assertTrue(2 <= scene["bulb_count"] <= 8)
            self.assertTrue(2 <= scene["switch_count"] <= 6)
            self.assertEqual(list(scene["activation_frames"].values()), list(range(20, 20 + 3 * len(scene["activation_order"]), 3)))

    def test_reject_invalid_candidate(self):
        for index in [-1, 10000, "1", True]:
            with self.assertRaises(ValueError):
                construct(index)

    def test_switch_blades_stay_inside_their_layout_cell(self):
        for i in [0, 8, 2511, 4999, 5002, 7499, 7500, 7518, 9999]:
            netlist = construct(i)["netlist"]
            for edge in netlist["edges"]:
                if edge["kind"] in ("switch", "bulb"):
                    a, b = netlist["nodes"][edge["u"]], netlist["nodes"][edge["v"]]
                    self.assertEqual(b[0] - a[0], 32)
                    self.assertEqual(a[1], b[1])


if __name__ == "__main__":
    unittest.main()
