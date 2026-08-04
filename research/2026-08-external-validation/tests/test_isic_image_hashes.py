from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from isic_image_hashes import hamming64, image_hashes
from sync_isic_s3_delta import parse_page


class IsicImageHashesTest(unittest.TestCase):
    def test_s3_page_parser(self) -> None:
        payload = b"""<?xml version='1.0' encoding='UTF-8'?>
        <ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>
          <IsTruncated>true</IsTruncated>
          <Contents><Key>images/ISIC_1.jpg</Key><LastModified>2026-01-01T00:00:00Z</LastModified><ETag>&quot;abc&quot;</ETag><Size>123</Size></Contents>
          <NextContinuationToken>next-token</NextContinuationToken>
        </ListBucketResult>"""
        objects, token = parse_page(payload)
        self.assertEqual(token, "next-token")
        self.assertEqual(
            objects,
            [
                {
                    "key": "images/ISIC_1.jpg",
                    "size": 123,
                    "last_modified": "2026-01-01T00:00:00Z",
                    "etag": "abc",
                }
            ],
        )

    def test_perceptual_hash_survives_resize_and_jpeg_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            y, x = np.mgrid[:180, :240]
            array = np.stack(
                (
                    (x * 255 // 239),
                    (y * 255 // 179),
                    ((x + 2 * y) % 256),
                ),
                axis=2,
            ).astype(np.uint8)
            original = root / "original.png"
            encoded = root / "encoded.jpg"
            Image.fromarray(array, "RGB").save(original)
            Image.fromarray(array, "RGB").resize((480, 360)).save(
                encoded, quality=88
            )

            original_hashes = image_hashes(original)
            encoded_hashes = image_hashes(encoded)

            self.assertNotEqual(
                original_hashes["file_sha256"], encoded_hashes["file_sha256"]
            )
            self.assertLessEqual(
                hamming64(
                    str(original_hashes["phash64"]),
                    str(encoded_hashes["phash64"]),
                ),
                8,
            )
            self.assertLessEqual(
                hamming64(
                    str(original_hashes["dhash64"]),
                    str(encoded_hashes["dhash64"]),
                ),
                10,
            )
            fast_hashes = image_hashes(encoded, max_decode_dimension=128)
            self.assertEqual(fast_hashes["file_sha256"], encoded_hashes["file_sha256"])
            self.assertEqual(
                fast_hashes["hash_profile"], "fast-decode-128-normalized-v2"
            )
            self.assertIsNone(fast_hashes["pixel_sha256"])
            self.assertLessEqual(
                hamming64(
                    str(fast_hashes["phash64"]),
                    str(encoded_hashes["phash64"]),
                ),
                8,
            )

    def test_byte_hash_changes_when_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.png"
            second = root / "second.png"
            array = np.zeros((32, 32, 3), dtype=np.uint8)
            Image.fromarray(array, "RGB").save(first)
            array[0, 0] = 255
            Image.fromarray(array, "RGB").save(second)
            self.assertNotEqual(
                image_hashes(first)["file_sha256"], image_hashes(second)["file_sha256"]
            )


if __name__ == "__main__":
    unittest.main()
