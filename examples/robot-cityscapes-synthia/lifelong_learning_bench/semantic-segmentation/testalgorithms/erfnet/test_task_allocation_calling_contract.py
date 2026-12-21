import unittest

from task_allocation_by_domain import TaskAllocationByOrigin


class _MockBaseDataSource:
    def __init__(self, paths):
        self.x = [(p,) for p in paths]


class TestSednaCallingContract(unittest.TestCase):
    def test_task_extractor_passed_via_init(self):
        stp = TaskAllocationByOrigin(
            task_extractor={"Synthia": 0, "Cityscapes": 1, "Cloud-Robotics": 2}
        )
        samples = _MockBaseDataSource([
            "/data/Synthia/img_001.png",
            "/data/Cityscapes/img_002.png",
            "/data/Cloud-Robotics/img_003.png",
        ])

        returned_samples, allocations = stp(samples=samples)

        self.assertIs(returned_samples, samples)
        self.assertEqual(allocations, [0, 1, 2])

    def test_task_extractor_passed_via_call(self):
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

    def test_default_task_extractor_order(self):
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
