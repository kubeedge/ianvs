"""Tests for the simulation config and system admin."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import shutil
import threading
import unittest
from unittest import mock

from core.cmd.obj.benchmarkingjob import BenchmarkingJob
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
        ok = mock.Mock(returncode=0, stderr=b"")
        with mock.patch.object(admin, "_run", return_value=ok) as run, \
                mock.patch.dict(admin.os.environ, {}, clear=True):
            admin._fetch_installer()
            self.assertEqual(run.call_args[0][0][-1], admin.SEDNA_INSTALL_URL)
        with mock.patch.object(admin, "_run", return_value=ok) as run, \
                mock.patch.dict(admin.os.environ, {"SEDNA_INSTALL_URL": "file:///x.sh"}):
            admin._fetch_installer()
            self.assertEqual(run.call_args[0][0][-1], "file:///x.sh")

    @unittest.skipUnless(shutil.which("curl"), "installer downloads require curl")
    def test_installer_retries_transient_http_errors_only(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                if self.path == "/missing":
                    self.send_error(404)
                elif len(requests) == 1:
                    self.send_error(503)
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"#!/bin/bash\n")

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with mock.patch.dict(admin.os.environ, {"NO_PROXY": "127.0.0.1",
                                               "no_proxy": "127.0.0.1"}):
            admin.os.environ["SEDNA_INSTALL_URL"] = url + "/install"
            with self.assertLogs(admin.LOGGER, level="WARNING") as logs:
                self.assertEqual(admin._fetch_installer(), b"#!/bin/bash\n")
            self.assertIn("503", logs.output[0])
            with mock.patch.object(admin.LOGGER, "warning") as warning:
                self.assertEqual(admin._fetch_installer(), b"#!/bin/bash\n")
                warning.assert_not_called()
            admin.os.environ["SEDNA_INSTALL_URL"] = url + "/missing"
            with self.assertRaisesRegex(RuntimeError, r"curl.*22.*404"):
                admin._fetch_installer()
        self.assertEqual(requests, ["/install", "/install", "/install", "/missing"])

    def test_missing_curl(self):
        with mock.patch.object(admin, "_run", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "curl"):
                admin._fetch_installer()

    def test_job_reuses_installer_when_preparation_fails(self):
        with mock.patch.object(BenchmarkingJob, "_parse_config"):
            job = BenchmarkingJob({})
        job.simulation = Simulation({"cluster_name": "c"})
        job.test_env = mock.Mock()
        job.test_env.prepare.side_effect = RuntimeError("prepare failed")
        with mock.patch.object(admin, "check_host_enviroment"), \
                mock.patch.object(admin, "_fetch_installer", side_effect=[b"script"]), \
                mock.patch.object(admin, "_run", return_value=mock.Mock(returncode=0)) as run:
            with self.assertRaisesRegex(RuntimeError, "prepare failed"):
                job.run()
        self.assertEqual(run.call_args.args[0], ["bash", "-s", "--", "clean"])
        self.assertEqual(run.call_args.kwargs["input"], b"script")

    def test_failed_build_reuses_installer_for_cleanup(self):
        sim = Simulation({"cluster_name": "c"})
        with mock.patch.object(admin, "check_host_enviroment"), \
                mock.patch.object(admin, "_fetch_installer", side_effect=[b"script"]), \
                mock.patch.object(admin, "_run", side_effect=[mock.Mock(returncode=1),
                                                             mock.Mock(returncode=0)]) as run:
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                admin.build_simulation_enviroment(sim)
        self.assertEqual(run.call_args.args[0], ["bash", "-s", "--", "clean"])
        self.assertEqual(run.call_args.kwargs["input"], b"script")

    def test_standalone_cleanup_downloads_installer(self):
        with mock.patch.object(admin, "_fetch_installer", return_value=b"script"), \
                mock.patch.object(admin, "_run", return_value=mock.Mock(returncode=7)) as run:
            self.assertEqual(admin.destroy_simulation_environment(Simulation({})), 7)
        self.assertEqual(run.call_args.kwargs["input"], b"script")


if __name__ == "__main__":
    unittest.main()
