# Copyright 2026 The KubeEdge Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resolve optional inventory Python hooks without invoking a shell."""

import sys
from pathlib import Path
from typing import List, Mapping, Optional


def script_hook_command(
    repo_root: Path, example: Mapping[str, object], key: str
) -> Optional[List[str]]:
    """Require a hook to be an existing Python file inside this checkout."""
    value = example.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty repository-relative path.")
    relative = Path(value)
    root = repo_root.resolve()
    path = (root / relative).resolve()
    if relative.is_absolute() or root not in path.parents:
        raise ValueError(f"{key} must remain inside the repository.")
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"{key} must name an existing Python script.")
    return [sys.executable, str(path)]
