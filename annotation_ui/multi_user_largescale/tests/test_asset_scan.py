"""Asset scanning preserves resolved paths while avoiding repeated realpath work."""

from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from annotation_core import AnnotationService


class AssetScanTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="annotation-asset-scan-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / "images"
        self.images.mkdir()

    def test_regular_images_keep_sorted_resolved_paths_and_filter_other_files(self):
        second = self.images / "zebra.JPG"
        first = self.images / "alpha.png"
        for path in [second, first, self.images / "notes.txt"]:
            path.write_bytes(b"image fixture")
        (self.images / "directory.png").mkdir()
        scanned = AnnotationService._images(self.images)
        self.assertEqual(list(scanned), ["alpha", "zebra"])
        self.assertEqual(scanned, {"alpha": str(first.resolve()), "zebra": str(second.resolve())})

    def test_file_symlinks_resolve_to_targets_and_broken_links_are_skipped(self):
        first_target = self.root / "target_one.png"
        second_target = self.root / "target_two.jpg"
        first_target.write_bytes(b"first")
        second_target.write_bytes(b"second")
        alias = self.images / "alias.png"
        alias.symlink_to(first_target)
        (self.images / "relative.jpeg").symlink_to(Path("..") / second_target.name)
        (self.images / "missing.png").symlink_to(self.root / "does_not_exist.png")
        self.assertEqual(AnnotationService._images(self.images), {
            "alias": str(first_target.resolve()), "relative": str(second_target.resolve())})

    def test_directory_symlink_keeps_the_same_resolved_paths_as_direct_directory(self):
        picture = self.images / "normal.webp"
        picture.write_bytes(b"image fixture")
        outside = self.root / "outside.png"
        outside.write_bytes(b"linked fixture")
        (self.images / "linked.png").symlink_to(outside)
        alias = self.root / "directory_alias"
        alias.symlink_to(self.images, target_is_directory=True)
        self.assertEqual(AnnotationService._images(alias), AnnotationService._images(self.images))
        self.assertEqual(AnnotationService._images(alias)["normal"], str(picture.resolve()))

    def test_missing_directory_or_regular_file_returns_empty_inventory(self):
        self.assertEqual(AnnotationService._images(self.root / "missing"), {})
        regular_file = self.root / "ordinary.png"
        regular_file.write_bytes(b"not a directory")
        self.assertEqual(AnnotationService._images(regular_file), {})

    def test_duplicate_image_stems_still_raise_a_clear_error(self):
        (self.images / "same.png").write_bytes(b"first")
        (self.images / "same.JPG").write_bytes(b"second")
        with self.assertRaisesRegex(ValueError, "重名图片主干.*same"):
            AnnotationService._images(self.images)

    def test_add_delete_replace_and_symlink_target_changes_are_visible_on_next_scan(self):
        original = self.images / "original.png"
        original.write_bytes(b"first")
        self.assertEqual(set(AnnotationService._images(self.images)), {"original"})
        added = self.images / "added.bmp"
        added.write_bytes(b"new")
        self.assertEqual(set(AnnotationService._images(self.images)), {"added", "original"})
        original.unlink()
        self.assertEqual(set(AnnotationService._images(self.images)), {"added"})
        # Replace a regular file with a symlink under the same filename.
        target = self.root / "new_target.png"
        target.write_bytes(b"replacement")
        added.unlink()
        added.symlink_to(target)
        self.assertEqual(AnnotationService._images(self.images), {"added": str(target.resolve())})
        newer_target = self.root / "newer_target.png"
        newer_target.write_bytes(b"new target")
        added.unlink()
        added.symlink_to(newer_target)
        self.assertEqual(AnnotationService._images(self.images), {"added": str(newer_target.resolve())})
        added.unlink()
        added.mkdir()
        self.assertEqual(AnnotationService._images(self.images), {})
        added.rmdir()
        added.write_bytes(b"regular file again")
        self.assertEqual(AnnotationService._images(self.images), {"added": str(added.resolve())})


if __name__ == "__main__":
    unittest.main()
