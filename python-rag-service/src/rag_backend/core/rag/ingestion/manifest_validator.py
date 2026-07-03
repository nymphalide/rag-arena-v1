# rag-tier: inner
"""Pure manifest-drift validation.
"""
from typing import Dict

from rag_backend.core.models.corpus_manifest import CorpusManifest


class ManifestDriftError(Exception):
    """Raised when on-disk files do not match the manifest's checksums."""
    pass


class ManifestValidator:
    """
    Stateless, pure validation of corpus integrity.

    """

    @staticmethod
    def verify(manifest: CorpusManifest, actual_hashes: Dict[str, str]) -> None:
        """Assert that the manifest's named files are present and unchanged.
        """
        expected_files = set(manifest.files.keys())
        actual_files = set(actual_hashes.keys())

        missing_files = expected_files - actual_files
        if missing_files:
            raise ManifestDriftError(
                "Manifest names files that are not on disk.\n"
                f"Missing expected files: {missing_files}"
            )

        # 2. Cryptographic check: content checksums of all named files.
        for file_name, expected_hash in manifest.files.items():
            actual_hash = actual_hashes[file_name]
            if actual_hash != expected_hash:
                raise ManifestDriftError(
                    f"Checksum mismatch for '{file_name}'.\n"
                    f"Expected: {expected_hash}\n"
                    f"Actual:   {actual_hash}\n"
                    "The physical file has been modified since the "
                    "manifest was snapshotted."
                )