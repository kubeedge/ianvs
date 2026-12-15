"""Tests for network ratio handling in the speculative-decoding runtime."""

import unittest
from types import SimpleNamespace

from common.runtime import NetworkSimulator, init_network_runtime


class NetworkUplinkRatioTest(unittest.TestCase):
    def test_direct_simulator_preserves_zero_ratio(self):
        for ratio in (0, 0.0, "0"):
            with self.subTest(ratio=ratio):
                simulator = NetworkSimulator(rtt_ms=100, uplink_ratio=ratio)
                self.assertEqual(simulator.sample_base_delays(), (0.0, 100.0))

    def test_direct_simulator_uses_default_for_missing_or_empty_ratio(self):
        for kwargs in ({}, {"uplink_ratio": None}, {"uplink_ratio": ""}):
            with self.subTest(kwargs=kwargs):
                simulator = NetworkSimulator(rtt_ms=100, **kwargs)
                self.assertEqual(simulator.sample_base_delays(), (50.0, 50.0))
    def test_runtime_initialization_preserves_zero_ratio(self):
        for ratio in (0, 0.0, "0"):
            with self.subTest(ratio=ratio):
                wrapper = SimpleNamespace()
                init_network_runtime(
                    wrapper,
                    {"network_uplink_ratio": ratio, "network_rtt_ms": 100},
                    include_breakdown=True,
                )
                result = wrapper.network.simulate(0, 0)

                self.assertEqual(wrapper.network_uplink_ratio, 0.0)
                self.assertEqual(
                    (result["uplink_propagation_ms"],
                     result["downlink_propagation_ms"]),
                    (0.0, 100.0),
                )

    def test_negative_ratio_clamps_to_zero_through_runtime(self):
        wrapper = SimpleNamespace()
        init_network_runtime(
            wrapper,
            {"network_uplink_ratio": -0.25, "network_rtt_ms": 100},
            include_breakdown=True,
        )
        result = wrapper.network.simulate(0, 0)

        self.assertEqual(wrapper.network_uplink_ratio, 0.0)
        self.assertEqual(
            (result["uplink_propagation_ms"],
             result["downlink_propagation_ms"]),
            (0.0, 100.0),
        )

    def test_missing_or_empty_ratio_uses_default(self):
        for ratio_config in ({}, {"network_uplink_ratio": ""}):
            with self.subTest(ratio_config=ratio_config):
                wrapper = SimpleNamespace()
                config = {"network_rtt_ms": 100, **ratio_config}
                init_network_runtime(wrapper, config, include_breakdown=True)
                result = wrapper.network.simulate(0, 0)

                self.assertEqual(wrapper.network_uplink_ratio, 0.5)
                self.assertEqual(
                    (result["uplink_propagation_ms"],
                     result["downlink_propagation_ms"]),
                    (50.0, 50.0),
                )

    def test_ratio_above_one_clamps_to_one(self):
        simulator = NetworkSimulator(rtt_ms=100, uplink_ratio=1.5)
        self.assertEqual(simulator.sample_base_delays(), (100.0, 0.0))


if __name__ == "__main__":
    unittest.main()
