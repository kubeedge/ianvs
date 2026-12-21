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
        # sedna-0.6.0.1 (dict config) passes task_extractor to __init__,
        # while sedna-0.6.0.2 (instance passed by Ianvs core) also passes it
        # to __call__. Fall back to the same origin->index order used by
        # TaskDefinitionByOrigin if neither supplies one.
        self.task_extractor = (
            task_extractor
            if task_extractor is not None
            else {origin: idx for idx, origin in enumerate(self.origins)}
        )

    def __call__(self, samples: BaseDataSource, task_extractor=None):
        extractor = (
            task_extractor if task_extractor is not None else self.task_extractor
        )
        if extractor is None:
            extractor = {origin: idx for idx, origin in enumerate(self.origins)}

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
