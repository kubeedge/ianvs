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

"""Inventory benchmark names must stay unique so --example selects one job."""

from collections import Counter
from pathlib import Path

from services.inventory_loader import load_inventory_examples

INVENTORY = Path(__file__).resolve().parents[1] / "data" / "example_inventory.yaml"


def test_inventory_benchmark_names_are_unique():
    entries = load_inventory_examples(INVENTORY, active_only=False)
    names = [str(entry.get("name", "")) for entry in entries]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    assert duplicates == []
