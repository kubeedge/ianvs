import unittest

from task_allocation_by_domain import TaskAllocationByOrigin


class _Samples:
    def __init__(self, paths):
        self.x = [(p,) for p in paths]


class TestDomainMatching(unittest.TestCase):
    def setUp(self):
        self.stp = TaskAllocationByOrigin()
        self.idx = self.stp.task_extractor  # origin -> task index

    def _alloc(self, paths):
        return self.stp(samples=_Samples(paths))[1]

    def test_parent_folder_named_like_another_domain(self):
        paths = [
            "/home/me/Cityscapes-exp/mdil-ss/Synthia/rgb/a.png",
            "/home/me/Synthia-runs/mdil-ss/Cloud-Robotics/rgb/b.png",
        ]
        self.assertEqual(self._alloc(paths),
                         [self.idx["Synthia"], self.idx["Cloud-Robotics"]])

    def test_windows_style_separators(self):
        paths = ["C:\\data\\Cityscapes-copy\\mdil-ss\\Synthia\\a.png"]
        self.assertEqual(self._alloc(paths), [self.idx["Synthia"]])

    def test_substring_fallback_when_no_folder_matches(self):
        paths = ["/data/images/Cityscapes_000001.png"]
        self.assertEqual(self._alloc(paths), [self.idx["Cityscapes"]])


if __name__ == "__main__":
    unittest.main()
