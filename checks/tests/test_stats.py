"""Allocation diagnostics distinguish local-tree and communication capacities."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
from jztree.config import FofConfig, TreeConfig
from jztree.stats import AllocStats


class AllocationSuggestionTests(unittest.TestCase):
    def test_separate_allocation_suggestions(self):
        cfg = FofConfig(tree=TreeConfig(alloc_fac_nodes=2.),
                        alloc_fac_comm_nodes=3., alloc_fac_comm_particles=4.)
        out = StringIO()
        with redirect_stdout(out):
            AllocStats(max_node_frac=.5, max_node_frac_interaction=.9,
                       max_part_frac_interaction=.6).print_suggestions(cfg)
        text = out.getvalue()
        self.assertIn('alloc_fac_nodes at most from 2.0 to 1.00', text)
        self.assertIn('alloc_fac_comm_nodes: 2.70', text)
        self.assertIn('alloc_fac_comm_particles: 2.40', text)

    def test_remote_only_statistics_do_not_recommend_local_changes(self):
        out = StringIO()
        with redirect_stdout(out):
            AllocStats(max_node_frac_interaction=.1).print_suggestions(FofConfig())
        text = out.getvalue()
        self.assertNotIn('Could decrease alloc_fac_nodes', text)
        self.assertIn('alloc_fac_comm_nodes: 1.00', text)


class ScopeTests(unittest.TestCase):
    def test_scoped_statistics(self):
        import jax
        import jax.numpy as jnp
        from jztree.stats import scope, statistics, stats_callback

        def record(nfilled):
            stats_callback("allocation", AllocStats.record_filled_nodes, nfilled, 100)

        def f(a, b):
            record(a)
            with scope("fmm"):
                record(b)
            return a

        with statistics() as st:
            jax.jit(f)(jnp.int32(10), jnp.int32(50)).block_until_ready()
            jax.effects_barrier()
        self.assertAlmostEqual(st.allocation.max_node_frac, 0.1)
        self.assertEqual(list(st.scoped), ["fmm"])
        self.assertAlmostEqual(st.scoped["fmm"].allocation.max_node_frac, 0.5)
