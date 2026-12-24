from sedna.datasources import BaseDataSource
from sedna.common.class_factory import ClassFactory, ClassType

__all__ = ('TaskAllocationByDomain',)


@ClassFactory.register(ClassType.STP, alias="TaskAllocationByDomain")
class TaskAllocationByOrigin:
    """
    Corresponding to `TaskDefinitionByOrigin`

    Parameters
    ----------
    task_extractor : Dict
        used to match target tasks
    origins: List[Metadata]
        metadata is usually a class feature
        label with finite values.
    """

    def __init__(self, task_extractor=None, **kwargs):
        self.default_origin = kwargs.get("default", None)
        self.origins = kwargs.get(
            "origins", ["Cityscapes", "Synthia", "Cloud-Robotics"]
        )
        self.task_extractor = (
            task_extractor
            if task_extractor is not None
            else {origin: idx for idx, origin in enumerate(self.origins)}
        )

    def __call__(self, samples: BaseDataSource, task_extractor=None):
        extractor = task_extractor if task_extractor is not None else self.task_extractor

        if self.default_origin:
            return samples, [int(extractor.get(self.default_origin))] * len(samples.x)

        categories = self.origins

        sample_origins = []
        for _x in samples.x:
            sample_path = (
                _x[0]
                if not isinstance(_x, str) and hasattr(_x, "__getitem__")
                else _x
            )
            sample_origin = None
            parts = sample_path.replace("\\", "/").split("/")
            for category in categories:
                if category in parts:
                    sample_origin = category
                    break
            if sample_origin is None:
                for category in categories:
                    if category in sample_path:
                        sample_origin = category
                        break
            if sample_origin is None:
                sample_origin = self.default_origin if self.default_origin else categories[0]
            sample_origins.append(sample_origin)

        allocations = [int(extractor.get(sample_origin))
                       for sample_origin in sample_origins]

        return samples, allocations
