"""UI integration tests with synthetic scenes and temporary user accounts."""

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
from gradio_client import Client
from PIL import Image

import annotation_app as ui
from annotation_core import AnnotationService, atomic_write_json
from auth_store import AccountStore


class AnnotationAppTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.datasets = self.root / "datasets"
        for index in range(12):
            name = f"scene_{index:02d}.png"
            for folder, color in [("input", (index, 20, 30)),
                                  ("res/imgs/method_a", (20, index, 30)),
                                  ("res/imgs/method_b", (30, 20, index))]:
                path = self.datasets / "example" / folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 12), color).save(path)
        self.service = AnnotationService(self.root / "app", self.datasets)
        self.service.initialize()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.service_patch = patch.object(ui, "SERVICE", self.service)
        self.cache_patch = patch.object(ui, "IMAGE_CACHE", self.cache)
        self.service_patch.start()
        self.cache_patch.start()
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(self.service_patch.stop)
        self.addCleanup(self.cache_patch.stop)
        self.request = SimpleNamespace(username="alice")

    def finish_task1(self):
        state = self.service.build_state("alice", "example", "task1")
        for index in range(len(state["items"])):
            state["idx"] = index
            state = self.service.save_selection(state, "res01")
        atomic_write_json(self.service.gate_path, {"example": 1})

    def test_task_menu_obeys_live_gate(self):
        self.assertEqual(ui.task_options("example")[0]["value"], "task1")
        self.assertEqual(len(ui.task_options("example")[0]["choices"]), 1)
        self.finish_task1()
        update, _ = ui.task_options("example", "task2")
        self.assertEqual(update["value"], "task2")
        self.assertEqual(len(update["choices"]), 2)

    def test_navigation_saves_best_and_blocks_unanswered_next(self):
        state = self.service.build_state("alice", "example", "task1")
        blank = ui.go_next(state, ui.UNSET, self.request)
        self.assertEqual(blank[0]["idx"], 0)
        selected = ui.make_selector(1)(state, self.request)[0]
        output = ui.go_next(state, selected, self.request)
        self.assertEqual(output[0]["idx"], 1)
        result = self.service.load_results("alice", "example", "task1")
        self.assertEqual(len(result["label_info"]), 1)
        self.assertNotIn("comp", result["label_info"][0])
        self.assertEqual(len(output), 20)

    def test_task1_review_is_read_only(self):
        self.finish_task1()
        state = self.service.build_state("alice", "example", "task1")
        before = self.service.load_results("alice", "example", "task1")
        output = ui.go_next(state, "res02", self.request)
        self.assertEqual(output[0]["idx"], 1)
        self.assertFalse(output[9]["interactive"])
        self.assertEqual(before, self.service.load_results("alice", "example", "task1"))

    def test_exit_and_switch_save_answers(self):
        state = self.service.build_state("alice", "example", "task1")
        output = ui.toggle_annotation(state, "example", "task1", "res02", self.request)
        self.assertFalse(output[0])
        self.assertEqual(len(self.service.load_results("alice", "example", "task1")["label_info"]), 1)
        state = self.service.build_state("alice", "example", "task1")
        output = ui.change_task("task1", state, "res01", self.request)
        self.assertFalse(output[1])
        self.assertEqual(len(self.service.load_results("alice", "example", "task1")["label_info"]), 2)

    def test_task2_pairs_are_anonymous_and_save_pair_identity(self):
        self.finish_task1()
        state = self.service.build_state("alice", "example", "task2")
        rendered = ui.render(state)
        self.assertFalse(rendered[2]["visible"])
        grid = rendered[3]
        self.assertEqual(grid.count('class="pair-label"'), 10)
        self.assertEqual(grid.count("<img "), 20)
        self.assertNotIn("scene_", grid)
        self.assertNotIn("method_a", grid)
        self.assertNotIn("method_b", grid)
        pair = state["choices"][state["items"][0]]["res03"]
        ui.go_next(state, "res03", self.request)
        entry = self.service.load_results("alice", "example", "task2")["label_info"][0]
        self.assertEqual(entry["best"], {"img_name": pair["img_name"], "method": pair["method"]})
        atomic_write_json(self.service.gate_path, {"example": 0})
        output = ui.go_next(state, "res01", self.request)
        self.assertFalse(output[0])
        self.assertFalse(ui.go_prev(state, ui.UNSET, self.request)[0])
        self.assertEqual(ui.make_selector(1)(state, self.request)[0], ui.UNSET)

    def test_identity_cannot_save_another_user(self):
        state = self.service.build_state("alice", "example", "task1")
        output = ui.go_next(state, "res01", SimpleNamespace(username="bob"))
        self.assertFalse(output[0])
        self.assertFalse((self.service.results_dir / "example/task1/alice_eval.json").exists())
        self.assertFalse(ui.change_dataset("example", state, "res01", SimpleNamespace(username="bob"))[3])
        self.assertFalse(ui.change_task("task1", state, "res01", SimpleNamespace(username="bob"))[1])

    def test_failed_save_preserves_pending_answer(self):
        state = self.service.build_state("alice", "example", "task1")
        with patch.object(self.service, "save_selection", side_effect=OSError("temporary write failure")):
            outputs = [ui.go_next(state, "res02", self.request),
                       ui.toggle_annotation(state, "example", "task1", "res02", self.request),
                       ui.change_task("task1", state, "res02", self.request)[1:],
                       ui.change_dataset("example", state, "res02", self.request)[3:]]
        for output in outputs:
            self.assertEqual(output[0]["idx"], 0)
            self.assertEqual(output[4], "res02")
            self.assertEqual(output[10]["variant"], "primary")

    def test_rapid_actions_use_latest_session_answer_and_position(self):
        request = SimpleNamespace(username="alice", session_hash="synthetic-session")
        self.addCleanup(ui.clear_session, request)
        loaded = ui.toggle_annotation({}, "example", "task1", ui.UNSET, request)
        old_state = loaded[0]
        ui.make_selector(2)(old_state, request)
        # Simulate navigation sent before the selected control reached the browser.
        next_output = ui.go_next(old_state, ui.UNSET, request)
        self.assertEqual(next_output[0]["idx"], 1)
        old_item = old_state["items"][0]
        self.assertEqual(next_output[0]["entries"][old_item]["best"],
                         old_state["choices"][old_item]["res02"]["method"])
        ui.make_selector(1)(old_state, request)
        next_output = ui.go_next(old_state, ui.UNSET, request)
        self.assertEqual(next_output[0]["idx"], 2)
        self.assertEqual(len(next_output[0]["entries"]), 2)

    def test_late_click_from_previous_page_cannot_change_next_group(self):
        request = SimpleNamespace(username="alice", session_hash="stale-page-session")
        self.addCleanup(ui.clear_session, request)
        old_state = ui.toggle_annotation({}, "example", "task1", ui.UNSET, request)[0]
        old_token = ui.page_token(old_state)
        ui.make_selector(1)(old_state, request, old_token)
        current = ui.go_next(old_state, ui.UNSET, request, old_token)[0]
        late = ui.make_selector(2)(old_state, request, old_token)
        self.assertEqual(late[0], ui.UNSET)
        self.assertIn("未应用", late[-1])
        ui.make_selector(2)(current, request, ui.page_token(current))
        late = ui.make_selector(1)(old_state, request, old_token)
        self.assertEqual(late[0], "res02")
        repeated = ui.go_next(old_state, "res01", request, old_token)
        self.assertEqual(repeated[0]["idx"], current["idx"])
        self.assertEqual(len(self.service.load_results("alice", "example", "task1")["label_info"]), 1)

    def test_real_gradio_login_and_rendered_file_route(self):
        accounts = AccountStore(str(self.root / "accounts.json"))
        accounts.set_password("alice", "synthetic-unique-password")
        demo, css = ui.create_demo()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        demo.queue().launch(server_name="127.0.0.1", server_port=port,
                            auth=accounts.verify, allowed_paths=[str(self.cache)],
                            prevent_thread_lock=True, quiet=True, css=css)
        self.addCleanup(demo.close)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", follow_redirects=True, trust_env=False) as client:
            self.assertEqual(client.post("/login", data={"username": "alice", "password": "wrong"}).status_code, 400)
            response = client.post("/login", data={"username": "alice", "password": "synthetic-unique-password"})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["success"])
            self.assertEqual(client.get("/config").status_code, 200)
            state = self.service.build_state("alice", "example", "task1")
            ui.render(state)
            image = next(self.cache.glob("*.png"))
            response = client.get("/gradio_api/file=" + str(image))
            self.assertEqual(response.status_code, 200)
            self.assertIn("image/png", response.headers["content-type"])
        # Exercise Gradio's real request injection, queued events and hidden states.
        client = Client(f"http://127.0.0.1:{port}",
                        auth=("alice", "synthetic-unique-password"), verbose=False)
        self.addCleanup(client.close)
        client.predict("example", "task1", api_name="/toggle_annotation")
        context = ui.page_token(self.service.build_state("alice", "example", "task1"))
        client.predict(context, api_name="/select_1")
        client.predict(context, api_name="/go_next")
        self.assertEqual(len(self.service.load_results("alice", "example", "task1")["label_info"]), 1)
        self.finish_task1()
        client.predict("example", "task1", api_name="/toggle_annotation")
        # Refresh the task choices, as the browser does after reloading the page.
        client.predict("example", api_name="/load_identity")
        client.predict("example", "task2", api_name="/toggle_annotation")
        context = ui.page_token(self.service.build_state("alice", "example", "task2"))
        client.predict(context, api_name="/select_2")
        client.predict(context, api_name="/go_next")
        results = self.service.load_results("alice", "example", "task2")
        self.assertEqual(len(results["label_info"]), 1)
        self.assertIsInstance(results["label_info"][0]["best"], dict)


if __name__ == "__main__":
    unittest.main()
