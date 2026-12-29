"""Tests for the simulation config and system admin."""
import unittest
from unittest import mock

from core.cmd.obj import benchmarkingjob
from core.testcasecontroller.simulation import Simulation
from core.testcasecontroller.simulation import simulation as simulation_module
from core.testcasecontroller.simulation_system_admin import simulation_system_admin as admin


class SimulationConfigTest(unittest.TestCase):
    def test_valid(self):
        sim = Simulation({"cloud_number": 1, "edge_number": 2, "cluster_name": "c"})
        self.assertEqual((sim.cloud_number, sim.edge_number, sim.cluster_name), (1, 2, "c"))
        # another KubeEdge version is accepted, with a warning about the node image
        with mock.patch.object(simulation_module.LOGGER, "warning") as warning:
            self.assertEqual(Simulation({"kubeedge_version": "v1.20.0"}).kubeedge_version,
                             "v1.20.0")
            warning.assert_called_once()
            Simulation({"kubeedge_version": "1.21.0"})
            warning.assert_called_once()

    def test_defaults(self):
        self.assertEqual(Simulation({}).kubeedge_version, "v1.21.0")
        self.assertEqual(Simulation({}).sedna_version, "v0.7.0")

    def test_invalid(self):
        for cfg in ({"cloud_number": True}, {"edge_number": -1},
                    {"cluster_name": 3}, {"cluster_name": " "},
                    {"edge_number": 10}, {"cloud_number": 3},
                    {"kubeedge_version": "latest"}, "x"):
            with self.assertRaises(ValueError):
                Simulation(cfg)


class AdminTest(unittest.TestCase):
    def test_missing_docker(self):
        with mock.patch.object(admin.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError):
                admin.check_host_docker()

    def test_env_versions(self):
        env = admin._installer_env(Simulation({"cluster_name": "c"}))
        self.assertEqual(env["KUBEEDGE_VERSION"], "v1.21.0")
        self.assertEqual(env["SEDNA_VERSION"], "v0.7.0")
        self.assertEqual(env["CLUSTER_NAME"], "c")
        # the installer resolves "latest" itself
        latest = admin._installer_env(Simulation({"sedna_version": "latest"}))
        self.assertEqual(latest["SEDNA_VERSION"], "latest")

    def test_installer_url(self):
        ok = mock.Mock(returncode=0, stdout=b"#!/bin/bash")
        with mock.patch.object(admin, "_run", return_value=ok) as run, \
                mock.patch.dict(admin.os.environ, {}, clear=True):
            admin._fetch_installer()
            self.assertEqual(run.call_args[0][0][-1], admin.SEDNA_INSTALL_URL)
        with mock.patch.object(admin, "_run", return_value=ok) as run, \
                mock.patch.dict(admin.os.environ, {"SEDNA_INSTALL_URL": "file:///x.sh"}):
            admin._fetch_installer()
            self.assertEqual(run.call_args[0][0][-1], "file:///x.sh")

    def test_failed_build_cleans_up(self):
        sim = Simulation({"cluster_name": "c"})
        with mock.patch.object(admin, "check_host_enviroment"), \
                mock.patch.object(admin, "_fetch_installer", return_value=b""), \
                mock.patch.object(admin, "_run", return_value=mock.Mock(returncode=1)), \
                mock.patch.object(admin, "destory_simulation_enviroment") as destroy:
            with self.assertRaises(RuntimeError):
                admin.build_simulation_enviroment(sim)
        destroy.assert_called_once_with(sim)


class SimulationTeardownTest(unittest.TestCase):
    def setUp(self):
        self.job = benchmarkingjob.BenchmarkingJob({
            "name": "probe",
            "test_object": {"type": "algorithms", "algorithms": ["dummy"]},
            "simulation": {"cluster_name": "probe"},
        })
        self.job.test_env = mock.Mock()
        self.job.testcase_controller = mock.Mock()
        self.job.testcase_controller.run_testcases.return_value = ([], {})
        build = mock.patch.object(benchmarkingjob, "build_simulation_environment")
        destroy = mock.patch.object(benchmarkingjob, "destroy_simulation_environment")
        self.build = build.start()
        self.addCleanup(build.stop)
        self.destroy = destroy.start()
        self.addCleanup(destroy.stop)

    def test_clean_success(self):
        self.destroy.return_value = 0
        self.job.run()
        self.destroy.assert_called_once_with(self.job.simulation)

    def test_clean_failure_after_success(self):
        self.destroy.return_value = 17
        with self.assertRaisesRegex(RuntimeError, "cleanup.*17"):
            self.job.run()

    def test_download_failure_after_success(self):
        self.destroy.side_effect = RuntimeError("installer unavailable")
        with self.assertRaisesRegex(RuntimeError, "installer unavailable"):
            self.job.run()

    def test_clean_failure_preserves_original_error(self):
        self.job.test_env.prepare.side_effect = ValueError("prepare failed")
        self.destroy.return_value = 17
        with self.assertLogs("ianvs", level="ERROR") as logs:
            with self.assertRaisesRegex(ValueError, "prepare failed"):
                self.job.run()
        self.assertIn("17", str(logs.output))

    def test_download_failure_preserves_original_error(self):
        self.job.test_env.prepare.side_effect = ValueError("prepare failed")
        self.destroy.side_effect = RuntimeError("installer unavailable")
        with self.assertLogs("ianvs", level="ERROR") as logs:
            with self.assertRaisesRegex(ValueError, "prepare failed"):
                self.job.run()
        self.assertIn("installer unavailable", str(logs.output))

    def test_host_mode_skips_teardown(self):
        self.job.simulation = None
        self.job.run()
        self.build.assert_not_called()
        self.destroy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
