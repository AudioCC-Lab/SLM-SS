"""Check first-run asset handling without downloading or loading any weights."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from .backend import assets
else:
    from backend import assets


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.separator = self.root / assets.SEPARATOR
        self.codec = self.root / assets.CODEC
        self.source = self.root / "cached"
        self.source.write_bytes(b"checkpoint")
        download = patch.object(assets, "_download", return_value=self.source)
        self.download = download.start()
        self.addCleanup(download.stop)

    def test_offline_reports_missing_paths(self):
        with self.assertRaises(FileNotFoundError) as caught:
            assets.prepare_assets(self.root, offline=True)
        for path in (self.separator, self.codec):
            self.assertIn(str(path), str(caught.exception))
            self.assertFalse(path.parent.exists())
        self.download.assert_not_called()

    def test_install_and_reuse(self):
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with patch.object(assets, "SEPARATOR_SHA256", digest), \
                patch.object(assets, "_codec", side_effect=lambda path: path.write_bytes(b"codec")):
            assets.prepare_assets(self.root)
        assets.prepare_assets(self.root, offline=True)
        assets.prepare_assets(self.root)
        self.download.assert_called_once()
        self.assertEqual(self.separator.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.codec.read_bytes(), b"codec")

    def test_missing_codec_uses_upstream_converter_only(self):
        self.separator.parent.mkdir(parents=True)
        self.separator.write_bytes(b"existing")
        converter = Mock()
        converter.convert.side_effect = lambda kind, source, dest: dest.write_bytes(b"converted")
        with patch.dict(sys.modules, prepare_external_checkpoint=converter):
            assets.prepare_assets(self.root)
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.args[0], "novateur/WavTokenizer-large-speech-75token")
        self.assertEqual(converter.convert.call_args.args[:2], ("wavtokenizer", self.source))
        self.assertEqual(self.codec.read_bytes(), b"converted")
        self.assertEqual(self.separator.read_bytes(), b"existing")

    def test_bad_hash_does_not_publish_partial_file(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            assets.prepare_assets(self.root)
        self.assertFalse(self.separator.exists())
        self.assertEqual(list(self.separator.parent.iterdir()), [])

    def test_no_overwrite_if_file_appears_during_install(self):
        def install(path):
            self.separator.write_bytes(b"other")
            path.write_bytes(b"download")

        with patch.object(assets, "_separator", side_effect=install), self.assertRaises(FileExistsError):
            assets.prepare_assets(self.root)
        self.assertEqual(self.separator.read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()
