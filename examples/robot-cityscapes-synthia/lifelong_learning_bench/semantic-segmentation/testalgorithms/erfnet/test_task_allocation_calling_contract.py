"""
Regression test for the Sedna calling contract fixed in issue #473.

Covers both Sedna wheels in resources/third_party/:
- sedna-0.6.0.1 (dict config): TaskAllocationByOrigin(task_extractor=...)(samples=...)
- sedna-0.6.0.2 (instance passed by Ianvs core):
  TaskAllocationByOrigin()(task_extractor=..., samples=...)
"""
import unittest

from task_allocation_by_domain import TaskAllocationByOrigin


class _MockBaseDataSource:
    """Minimal stand-in for sedna.datasources.BaseDataSource."""

    def __init__(self, paths):
        self.x = [(p,) for p in paths]


class TestSednaCallingContract(unittest.TestCase):
    def test_task_extractor_passed_via_init_not_call(self):
        """sedna-0.6.0.1 / dict-config pattern: task_extractor in __init__."""
        task_extractor = {"Synthia": 0, "Cityscapes": 1, "Cloud-Robotics": 2}
        stp = TaskAllocationByOrigin(task_extractor=task_extractor)
        samples = _MockBaseDataSource([
            "/data/Synthia/img_001.png",
            "/data/Cityscapes/img_002.png",
            "/data/Cloud-Robotics/img_003.png",
        ])

        returned_samples, allocations = stp(samples=samples)

        self.assertIs(returned_samples, samples)
        self.assertEqual(allocations, [0, 1, 2])

    def test_task_extractor_passed_via_call_sedna_0602(self):
        """sedna-0.6.0.2 / instance pattern: task_extractor passed to __call__."""
        stp = TaskAllocationByOrigin()
        samples = _MockBaseDataSource([
            "/data/Cityscapes/img_001.png",
            "/data/Synthia/img_002.png",
            "/data/Cloud-Robotics/img_003.png",
        ])
        task_extractor = {"Cityscapes": 0, "Synthia": 1, "Cloud-Robotics": 2}

        returned_samples, allocations = stp(
            task_extractor=task_extractor, samples=samples
        )

        self.assertIs(returned_samples, samples)
        self.assertEqual(allocations, [0, 1, 2])

    def test_missing_task_extractor_matches_task_definition_default(self):
        """Fallback mapping matches TaskDefinitionByOrigin default order."""
        stp = TaskAllocationByOrigin(task_extractor=None)
        samples = _MockBaseDataSource([
            "/data/Cityscapes/img_001.png",
            "/data/Synthia/img_002.png",
            "/data/Cloud-Robotics/img_003.png",
        ])

        _, allocations = stp(samples=samples)

        self.assertEqual(allocations, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
