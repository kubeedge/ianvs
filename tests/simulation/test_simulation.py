"""Tests for the simulation config and system admin."""
import unittest
from unittest import mock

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

    def _check_disk(self, free_gb, total_gb):
        docker = mock.Mock(returncode=0, stdout="/var/lib/docker\n")
        usage = mock.Mock(total=total_gb * 1024 ** 3, free=free_gb * 1024 ** 3)
        with mock.patch.object(admin, "_run", return_value=docker), \
                mock.patch.object(admin.shutil, "disk_usage", return_value=usage) as disk_usage, \
                mock.patch.object(admin, "LOGGER") as logger:
            try:
                admin.check_host_disk()
            finally:
                disk_usage.assert_called_once_with("/var/lib/docker")
        return logger

    def test_disk_limit_is_a_share_of_the_disk(self):
        # 28 GB free is too little on a 196 GB disk (limit 29.4 GB), but plenty on a 32 GB one
        with self.assertRaisesRegex(RuntimeError, "below 29.4 GB"):
            self._check_disk(free_gb=28, total_gb=196)
        logger = self._check_disk(free_gb=28, total_gb=32)
        logger.warning.assert_not_called()

    def test_disk_warns_when_the_build_may_cross_the_limit(self):
        logger = self._check_disk(free_gb=35, total_gb=196)
        logger.warning.assert_called_once()
        logger = self._check_disk(free_gb=40, total_gb=196)
        logger.warning.assert_not_called()

    def test_disk_check_skipped_without_docker_dir(self):
        for ret in (None, mock.Mock(returncode=1, stdout=""),
                    mock.Mock(returncode=0, stdout="/no/such/docker/dir\n")):
            with mock.patch.object(admin, "_run", return_value=ret), \
                    mock.patch.object(admin, "LOGGER") as logger:
                admin.check_host_disk()
            logger.warning.assert_called_once()

    def test_disk_checked_before_the_build_only_with_edge_nodes(self):
        for edge_number, calls in ((1, 1), (0, 0)):
            simulation = Simulation({"cloud_number": 1, "edge_number": edge_number})
            with mock.patch.object(admin, "check_host_enviroment"), \
                    mock.patch.object(admin, "check_host_disk") as check_disk, \
                    mock.patch.object(admin, "_fetch_installer", return_value=b""), \
                    mock.patch.object(admin, "_run", return_value=mock.Mock(returncode=0)):
                admin.build_simulation_enviroment(simulation)
            self.assertEqual(check_disk.call_count, calls)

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


if __name__ == "__main__":
    unittest.main()
