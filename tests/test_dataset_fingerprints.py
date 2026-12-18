import contextlib
import hashlib
import io
import sys
import unittest

from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from compare_benchmarks import validate_dataset_fingerprints


FINGERPRINT_FIELDS = (
    "training_image_sha256",
    "training_label_sha256",
    "validation_image_sha256",
    "validation_label_sha256",
    "evaluation_image_sha256",
    "evaluation_label_sha256"
)


def create_test_fingerprint(value):
    """
    Generate a valid SHA-256 fingerprint from synthetic data.
    """
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def create_test_experiment():
    """
    Create synthetic benchmark metadata without requiring
    downloaded datasets or previously generated results.
    """

    training_image_hash = create_test_fingerprint(
        "synthetic_training_images"
    )

    training_label_hash = create_test_fingerprint(
        "synthetic_training_labels"
    )

    validation_image_hash = create_test_fingerprint(
        "synthetic_validation_images"
    )

    validation_label_hash = create_test_fingerprint(
        "synthetic_validation_labels"
    )

    return {
        "mode": "development",
        "configuration": "baseline",

        "dataset": {
            "training_samples": 51000,
            "validation_samples": 9000,
            "evaluation_samples": 9000,
            "evaluation_split": "validation",

            "fingerprint_algorithm": "SHA-256",

            "training_image_sha256":
                training_image_hash,

            "training_label_sha256":
                training_label_hash,

            "validation_image_sha256":
                validation_image_hash,

            "validation_label_sha256":
                validation_label_hash,

            "evaluation_image_sha256":
                validation_image_hash,

            "evaluation_label_sha256":
                validation_label_hash
        }
    }


class TestDatasetFingerprints(unittest.TestCase):

    def setUp(self):
        # Create independent synthetic experiments.
        self.baseline = create_test_experiment()

        self.optimized = deepcopy(self.baseline)

        self.optimized["configuration"] = "optimized"

    def validate(self):
        # Suppress detailed validation messages during testing.
        with contextlib.redirect_stdout(io.StringIO()):
            return validate_dataset_fingerprints(
                self.baseline,
                self.optimized
            )

    def remove_fingerprints(self, experiment):
        dataset = experiment["dataset"]

        dataset.pop("fingerprint_algorithm", None)

        for field in FINGERPRINT_FIELDS:
            dataset.pop(field, None)

    def modify_fingerprint(self, field):
        original = self.optimized["dataset"][field]

        replacement = (
            "1" if original[0] == "0" else "0"
        )

        self.optimized["dataset"][field] = (
            replacement + original[1:]
        )

    def test_matching_fingerprints(self):
        result = self.validate()

        self.assertTrue(result["verified"])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["fingerprints_checked"], 6)
        self.assertEqual(result["mismatches"], [])

    def test_training_image_mismatch(self):
        self.modify_fingerprint(
            "training_image_sha256"
        )

        self.assertFalse(self.validate()["verified"])

    def test_training_label_mismatch(self):
        self.modify_fingerprint(
            "training_label_sha256"
        )

        self.assertFalse(self.validate()["verified"])

    def test_validation_image_mismatch(self):
        self.modify_fingerprint(
            "validation_image_sha256"
        )

        self.assertFalse(self.validate()["verified"])

    def test_validation_label_mismatch(self):
        self.modify_fingerprint(
            "validation_label_sha256"
        )

        self.assertFalse(self.validate()["verified"])

    def test_evaluation_image_mismatch(self):
        self.modify_fingerprint(
            "evaluation_image_sha256"
        )

        self.assertFalse(self.validate()["verified"])

    def test_evaluation_label_mismatch(self):
        self.modify_fingerprint(
            "evaluation_label_sha256"
        )

        self.assertFalse(self.validate()["verified"])

    def test_missing_fingerprint(self):
        del self.optimized["dataset"][
            "training_image_sha256"
        ]

        self.assertFalse(self.validate()["verified"])

    def test_malformed_fingerprint(self):
        self.optimized["dataset"][
            "training_image_sha256"
        ] = "invalid_hash"

        self.assertFalse(self.validate()["verified"])

    def test_non_hexadecimal_fingerprint(self):
        self.optimized["dataset"][
            "training_image_sha256"
        ] = "z" * 64

        self.assertFalse(self.validate()["verified"])

    def test_unsupported_algorithm(self):
        self.optimized["dataset"][
            "fingerprint_algorithm"
        ] = "MD5"

        self.assertFalse(self.validate()["verified"])

    def test_case_insensitive_fingerprints(self):
        for field in FINGERPRINT_FIELDS:
            self.optimized["dataset"][field] = (
                self.optimized["dataset"][field].upper()
            )

        self.assertTrue(self.validate()["verified"])

    def test_one_experiment_missing_fingerprints(self):
        self.remove_fingerprints(self.optimized)

        result = self.validate()

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "failed")

    def test_legacy_quick_mode(self):
        self.baseline["mode"] = "quick"
        self.optimized["mode"] = "quick"

        self.remove_fingerprints(self.baseline)
        self.remove_fingerprints(self.optimized)

        result = self.validate()

        self.assertFalse(result["verified"])
        self.assertEqual(
            result["status"],
            "legacy_unverified"
        )
        self.assertEqual(result["mismatches"], [])

    def test_development_requires_fingerprints(self):
        self.remove_fingerprints(self.baseline)
        self.remove_fingerprints(self.optimized)

        result = self.validate()

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "failed")

    def test_full_mode_requires_fingerprints(self):
        self.baseline["mode"] = "full"
        self.optimized["mode"] = "full"

        self.remove_fingerprints(self.baseline)
        self.remove_fingerprints(self.optimized)

        result = self.validate()

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "failed")

    def test_consistent_validation_partition_mismatch(self):
        # Change both hashes while preserving internal consistency.
        replacement = create_test_fingerprint(
            "different_validation_images"
        )

        self.optimized["dataset"][
            "validation_image_sha256"
        ] = replacement

        self.optimized["dataset"][
            "evaluation_image_sha256"
        ] = replacement

        result = self.validate()

        self.assertFalse(result["verified"])
        self.assertEqual(result["fingerprints_checked"], 6)

    def test_full_mode_matching_fingerprints(self):
        for experiment in (self.baseline, self.optimized):
            experiment["mode"] = "full"

            experiment["dataset"]["evaluation_split"] = "test"

            experiment["dataset"]["evaluation_samples"] = 10000

            experiment["dataset"][
                "evaluation_image_sha256"
            ] = create_test_fingerprint(
                "synthetic_test_images"
            )

            experiment["dataset"][
                "evaluation_label_sha256"
            ] = create_test_fingerprint(
                "synthetic_test_labels"
            )

        result = self.validate()

        self.assertTrue(result["verified"])
        self.assertEqual(result["fingerprints_checked"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)