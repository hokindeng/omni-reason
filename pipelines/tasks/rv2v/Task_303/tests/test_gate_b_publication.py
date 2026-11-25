import hashlib
import importlib.util
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = TASK_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class GateBPublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.publisher = load_script("publish_gate_b")
        cls.bundle_builder = load_script("build_gate_b_bundle")

    def test_task_scoped_s3_prefix_parser(self):
        bucket, key = self.publisher.parse_s3_uri(
            "s3://__OMNI_RV2V_BUCKET__/validation/Task_303_example/runs/abc/gate-b/"
        )
        self.assertEqual(bucket, "__OMNI_RV2V_BUCKET__")
        self.assertEqual(key, "validation/Task_303_example/runs/abc/gate-b")
        with self.assertRaises(ValueError):
            self.publisher.parse_s3_uri("s3://__OMNI_RV2V_BUCKET__/not-terminated")

    def test_sha256_checksum_encoding_matches_aws_wire_format(self):
        digest = hashlib.sha256(b"task-303").hexdigest()
        self.assertEqual(
            self.publisher.checksum_sha256(digest),
            "EXpVRAFgn6Iqyo29F7uvCwovu5Gps0Os9apLuO5c8QA=",
        )

    def test_review_html_defers_all_video_network_requests(self):
        rendered = """<!doctype html><body>
<video controls preload="metadata" src="https://example.test/reference.mp4" data-media-id="sample:reference:0" data-sample-id="sample"></video>
<video controls playsinline preload="metadata" src="https://example.test/input.mp4" data-media-id="sample:input" data-sample-id="sample" data-role="input"></video>
<video controls playsinline preload="metadata" src="https://example.test/target.mp4" data-media-id="sample:target" data-sample-id="sample" data-role="target"></video>
<button data-start-sample="sample">Start complete review</button>
</body>"""
        optimized = self.bundle_builder.optimize_review_html(rendered)
        self.assertEqual(optimized.count('preload="none"'), 3)
        self.assertEqual(optimized.count("data-media-src="), 3)
        self.assertNotIn('preload="metadata"', optimized)
        self.assertNotIn(' src="https://example.test/', optimized)
        self.assertIn("window.rv2vLoadMedia", optimized)
        self.assertIn('document.addEventListener("click"', optimized)

    def test_review_html_fails_closed_on_unrecognized_video_shape(self):
        with self.assertRaisesRegex(ValueError, "covered 0 of 1"):
            self.bundle_builder.optimize_review_html(
                '<html><body><video src="https://example.test/video.mp4"></video></body></html>'
            )


if __name__ == "__main__":
    unittest.main()
