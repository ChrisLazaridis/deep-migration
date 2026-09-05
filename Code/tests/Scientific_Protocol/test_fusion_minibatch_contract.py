import numpy as np

from Training.fusion_trainer import build_sampler_plan


def test_fusion_sampler_uses_actual_bounded_row_minibatches():
    plan = build_sampler_plan(9_001, 2, 73, batch_size=4096)

    assert plan["batch_size"] == 4096
    for order, batches in zip(plan["epoch_permutations"], plan["epoch_batches"]):
        assert sorted(order) == list(range(9_001))
        assert all(1 <= len(batch) <= 4096 for batch in batches)
        assert np.array_equal(
            np.concatenate([np.asarray(batch, dtype=np.int64) for batch in batches]),
            np.asarray(order, dtype=np.int64),
        )
