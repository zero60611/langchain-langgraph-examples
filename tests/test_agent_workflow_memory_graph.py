import unittest

from examples.agent_workflow_memory_graph import build_graph, run_turn


class AgentWorkflowMemoryGraphTest(unittest.TestCase):
    def test_agent_workflow_loops_and_persists_memory(self):
        graph = build_graph()
        thread_id = "test-thread"

        first = run_turn(
            graph,
            thread_id,
            "請分析目前貴金屬、外匯與股價指數的跨資產情境。",
        )

        self.assertTrue(first["quality_passed"])
        self.assertEqual(first["retry_count"], 2)
        self.assertIn("證據", first["final_answer"])
        self.assertIn("風險", first["final_answer"])

        second = run_turn(
            graph,
            thread_id,
            "延續上一輪，如果美元轉弱，黃金和股市會怎麼反應？",
        )

        self.assertTrue(second["quality_passed"])
        self.assertEqual(second["retry_count"], 2)
        self.assertGreaterEqual(len(second["conversation_memory"]), 4)
        self.assertTrue(any("貴金屬" in item for item in second["conversation_memory"]))
        self.assertTrue(any("美元轉弱" in item for item in second["conversation_memory"]))


if __name__ == "__main__":
    unittest.main()
