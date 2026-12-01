"""Task-two label clicks, pair identity and display-only resizing."""

import hashlib
from html.parser import HTMLParser
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
from PIL import Image

import annotation_app as ui
from annotation_core import AnnotationService, atomic_write_json


class PairMarkup(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.buttons = []
        self.images = []
        self.links = []
        self.feed(markup)

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "button" and "pair-label" in attributes.get("class", "").split():
            self.buttons.append(attributes)
        elif tag == "img":
            self.images.append(attributes)
        elif tag == "a":
            self.links.append(attributes)


class Task2InteractionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="largescale-task2-click-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        datasets = self.root / "datasets"
        self.original_hashes = {}
        for index in range(12):
            for folder, size, color in [
                ("input", (32 + index, 18 + index), (index, 20, 30)),
                ("res/imgs/method_a", (30, 20), (20, index, 30)),
                ("res/imgs/method_b", (24, 34), (30, 20, index)),
            ]:
                path = datasets / "example" / folder / f"scene_{index:02d}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", size, color).save(path)
                self.original_hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.service = AnnotationService(self.root / "app", datasets)
        self.service.initialize()
        state = self.service.build_state("alice", "example", "task1")
        for index in range(len(state["items"])):
            state["idx"] = index
            state = self.service.save_selection(state, "res01")
        atomic_write_json(self.service.gate_path, {"example": 1})
        self.state = self.service.build_state("alice", "example", "task2")
        self.cache = self.root / "cache"
        self.cache.mkdir()
        service_patch = patch.object(ui, "SERVICE", self.service)
        cache_patch = patch.object(ui, "IMAGE_CACHE", self.cache)
        service_patch.start()
        cache_patch.start()
        self.addCleanup(service_patch.stop)
        self.addCleanup(cache_patch.stop)
        self.request = SimpleNamespace(username="alice")
        self.task2_result = self.service.results_dir / "example" / "task2" / "alice_eval.json"

    def click(self, label="res03", *, state=None, selected=ui.UNSET,
              payload=None, request=None):
        state = self.state if state is None else state
        if payload is None:
            payload = {"label": label, "page_context": ui.page_token(state)}
        event = gr.EventData(None, payload)
        return ui.select_task2_pair(state, selected, event, request or self.request)

    def assert_highlight(self, markup, label):
        buttons = PairMarkup(markup).buttons
        self.assertEqual(len(buttons), 10)
        pressed = [button["data-label"] for button in buttons
                   if button.get("aria-pressed") == "true"]
        self.assertEqual(pressed, [label])
        for button in buttons:
            self.assertIn(button.get("aria-pressed"), {"true", "false"})

    def test_task2_uses_ten_anonymous_top_labels_and_hides_old_buttons(self):
        output = ui.render(self.state)
        self.assertEqual(len(output), 20)
        self.assertFalse(output[2]["visible"])
        markup = PairMarkup(output[3])
        self.assertEqual([button["data-label"] for button in markup.buttons],
                         [f"res{index:02d}" for index in range(1, 11)])
        self.assertTrue(all(button["data-page-context"] == ui.page_token(self.state)
                            for button in markup.buttons))
        self.assertEqual(len(markup.images), 20)
        self.assertEqual(len(markup.links), 20)
        self.assertTrue(all(link.get("target") == "_blank" for link in markup.links))
        self.assertFalse(any(update["visible"] for update in output[9:19]))
        self.assertNotIn("scene_", output[3])
        self.assertNotIn("method_a", output[3])
        self.assertNotIn("method_b", output[3])

    def test_label_click_updates_selection_and_highlight_without_saving(self):
        self.assertFalse(self.task2_result.exists())
        output = self.click()
        self.assertEqual(output[4], "res03")
        self.assertEqual(output[0]["idx"], 0)
        self.assert_highlight(output[3], "res03")
        self.assertFalse(self.task2_result.exists())
        self.assertFalse(any(update["visible"] for update in output[9:19]))
        changed = self.click("res06", state=output[0], selected=output[4])
        self.assert_highlight(changed[3], "res06")
        self.assertFalse(self.task2_result.exists())

    def test_a_b1_b2_pages_stay_anonymous_and_save_their_actual_methods(self):
        scene, _ = self.service.snapshot("example")
        state = self.state
        for expected_type in ("A", "B1", "B2"):
            item = state["items"][state["idx"]]
            self.assertEqual(scene["group_metadata"][item]["type"], expected_type)
            shown = ui.render(state)
            self.assertEqual(shown[3].count("<img "), 20)
            for hidden_identity in ("group_metadata", "bundle_", "method_a", "method_b", "scene_"):
                self.assertNotIn(hidden_identity, shown[3])
            for pair in state["choices"][item].values():
                winner = scene["winners"][pair["img_name"]]["method"]
                expected_winner = expected_type == "A" or (
                    expected_type == "B1" and pair["img_name"] == scene["anchors"][item]
                )
                self.assertEqual(pair["method"] == winner, expected_winner)
            clicked = self.click("res03", state=state)
            selected = state["choices"][item]["res03"]
            following = ui.go_next(clicked[0], clicked[4], self.request, clicked[19])
            saved = self.service.load_results("alice", "example", "task2")
            entry = next(entry for entry in saved["label_info"] if entry["img_name"] == item)
            self.assertEqual(entry["best"], {"img_name": selected["img_name"], "method": selected["method"]})
            state = following[0]

    def test_flip_saves_real_pair_identity_and_restores_highlight(self):
        clicked = self.click()
        anchor = clicked[0]["items"][0]
        pair = clicked[0]["choices"][anchor]["res03"]
        following = ui.go_next(clicked[0], clicked[4], self.request, clicked[19])
        self.assertEqual(following[0]["idx"], 1)
        result = self.service.load_results("alice", "example", "task2")
        self.assertEqual(len(result["label_info"]), 1)
        self.assertEqual(result["label_info"][0]["best"],
                         {"img_name": pair["img_name"], "method": pair["method"]})
        self.assertEqual(result["label_info"][0]["img_name"], anchor)
        previous = ui.go_prev(following[0], following[4], self.request, following[19])
        self.assertEqual(previous[0]["idx"], 0)
        self.assertEqual(previous[4], "res03")
        self.assert_highlight(previous[3], "res03")

    def test_invalid_event_payloads_do_not_select_or_write(self):
        context = ui.page_token(self.state)
        payloads = [[], "res03", 3, {}, {"label": "res11", "page_context": context},
                    {"label": ["res03"], "page_context": context},
                    {"label": "res03"},
                    {"label": "method_a", "page_context": context}]
        for payload in payloads:
            with self.subTest(payload=payload):
                output = self.click(payload=payload)
                self.assertEqual(output[4], ui.UNSET)
                self.assertFalse(self.task2_result.exists())
        event = gr.EventData(None, None)
        output = ui.select_task2_pair(self.state, ui.UNSET, event, self.request)
        self.assertEqual(output[4], ui.UNSET)
        self.assertFalse(self.task2_result.exists())

    def test_gate_and_identity_reject_label_clicks(self):
        output = self.click(request=SimpleNamespace(username="bob"))
        self.assertFalse(output[0])
        self.assertFalse(self.task2_result.exists())
        atomic_write_json(self.service.gate_path, {"example": 0})
        output = self.click()
        self.assertFalse(output[0])
        self.assertEqual(output[4], ui.UNSET)
        self.assertFalse(self.task2_result.exists())

    def test_old_page_click_does_not_replace_current_pending_answer(self):
        selected = self.click("res01")
        old_context = selected[19]
        following = ui.go_next(selected[0], selected[4], self.request, old_context)
        current = self.click("res07", state=following[0])
        result_before = self.task2_result.read_bytes()
        output = self.click("res03", state=current[0], selected=current[4],
                            payload={"label": "res03", "page_context": old_context})
        self.assertEqual(output[0]["idx"], 1)
        self.assertEqual(output[4], "res07")
        self.assert_highlight(output[3], "res07")
        self.assertEqual(result_before, self.task2_result.read_bytes())

    def test_session_cache_carries_header_selection_into_navigation(self):
        request = SimpleNamespace(username="alice", session_hash="task2-header-session")
        self.addCleanup(ui.clear_session, request)
        loaded = ui.toggle_annotation({}, "example", "task2", ui.UNSET, request)
        old_state, old_context = loaded[0], loaded[19]
        event = gr.EventData(None, {"label": "res04", "page_context": old_context})
        ui.select_task2_pair(old_state, ui.UNSET, event, request)
        following = ui.go_next(old_state, ui.UNSET, request, old_context)
        self.assertEqual(following[0]["idx"], 1)
        item = old_state["items"][0]
        pair = old_state["choices"][item]["res04"]
        self.assertEqual(following[0]["entries"][item]["best"],
                         {"img_name": pair["img_name"], "method": pair["method"]})
        stale = ui.select_task2_pair(old_state, ui.UNSET, event, request)
        self.assertEqual(stale[0]["idx"], 1)
        self.assertEqual(stale[4], ui.UNSET)
        self.assertEqual(len(self.service.load_results("alice", "example", "task2")["label_info"]), 1)

    def test_two_browser_sessions_keep_header_choices_separate(self):
        requests = [SimpleNamespace(username=username, session_hash=f"task2-header-{username}")
                    for username in ["alice", "bob"]]
        outputs = []
        for request, label in zip(requests, ["res02", "res08"]):
            self.addCleanup(ui.clear_session, request)
            loaded = ui.toggle_annotation({}, "example", "task2", ui.UNSET, request)
            event = gr.EventData(None, {"label": label, "page_context": loaded[19]})
            clicked = ui.select_task2_pair(loaded[0], ui.UNSET, event, request)
            outputs.append(clicked)
        self.assertEqual(outputs[0][4], "res02")
        self.assertEqual(outputs[1][4], "res08")
        for request, clicked, label in zip(requests, outputs, ["res02", "res08"]):
            following = ui.go_next(clicked[0], ui.UNSET, request, clicked[19])
            item = clicked[0]["items"][0]
            pair = clicked[0]["choices"][item][label]
            self.assertEqual(following[0]["entries"][item]["best"],
                             {"img_name": pair["img_name"], "method": pair["method"]})

    def test_task1_keeps_existing_buttons_and_rejects_task2_header_event(self):
        state = self.service.build_state("alice", "example", "task1")
        rendered = ui.render(state)
        self.assertTrue(all(update["visible"] for update in rendered[9:11]))
        self.assertFalse(any(update["visible"] for update in rendered[11:19]))
        before = self.service.load_results("alice", "example", "task1")
        event = gr.EventData(None, {"label": "res02", "page_context": ui.page_token(state)})
        output = ui.select_task2_pair(state, rendered[4], event, self.request)
        self.assertEqual(output[4], rendered[4])
        self.assertEqual(before, self.service.load_results("alice", "example", "task1"))

    def test_display_cache_resizes_both_halves_without_modifying_sources(self):
        ui.render(self.state)
        displayed = list(self.cache.glob("*.png"))
        self.assertEqual(len(displayed), 20)
        for path in displayed:
            with Image.open(path) as picture:
                self.assertEqual(picture.size, (512, 512))
        for path, digest in self.original_hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        pair = next(iter(self.state["choices"][self.state["items"][0]].values()))
        original_cache = ui.display_copy(pair["raw_path"])
        square_cache = ui.display_copy(pair["raw_path"], size=512)
        self.assertNotEqual(original_cache, square_cache)
        with Image.open(original_cache) as picture:
            self.assertNotEqual(picture.size, (512, 512))
        with Image.open(square_cache) as picture:
            self.assertEqual(picture.size, (512, 512))


if __name__ == "__main__":
    unittest.main()
