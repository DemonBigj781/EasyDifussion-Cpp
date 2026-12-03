"""Offline tests: python -m unittest discover -s tests -p test_refresh_gpu_enums.py"""
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

spec = importlib.util.spec_from_file_location('refresh_gpu_enums', Path(__file__).resolve().parents[1] / 'scripts/refresh_gpu_enums.py')
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)


def catalog(identifier='gpu-a'):
    return {'schema_version': '1.0', 'sources': [{'revision': 'synthetic'}],
            'gpus': [{'id': identifier, 'name': 'Synthetic GPU', 'vendor': 'Test'}]}


def encode(data):
    return json.dumps(data).encode()


class Regression(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'catalog.json'
        self.old = encode(catalog())
        self.new = encode(catalog('gpu-b'))
        self.path.write_bytes(self.old)
        self.now = 1700000000
        os.utime(self.path, (self.now, self.now))
        clock = patch.object(u.time, 'time', return_value=self.now)
        clock.start()
        self.addCleanup(clock.stop)
        network = patch.object(u, 'urlopen', side_effect=AssertionError('Unexpected download'))
        self.download = network.start()
        self.addCleanup(network.stop)

    def serve(self, raw):
        self.download.side_effect = None
        self.download.return_value = io.BytesIO(raw)

    def preserved(self):
        self.assertEqual(self.path.read_bytes(), self.old)
        self.assertEqual(self.path.stat().st_mtime, self.now)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_schema(self):
        self.assertEqual(u.validate(catalog()), 1)
        for version in (None, 2, '1.invalid', '1.', True):
            with self.subTest(version=version), self.assertRaises(ValueError):
                u.validate(dict(catalog(), schema_version=version))
        for data in ([], {}, dict(catalog(), gpus=[]), dict(catalog(), sources=None), dict(catalog(), gpus=[None])):
            with self.subTest(data=data), self.assertRaises(ValueError):
                u.validate(data)
        for key in ('id', 'name', 'vendor'):
            for value in ('', '  ', None, 42):
                data = catalog()
                data['gpus'][0][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    u.validate(data)

    def test_duplicate_ids(self):
        data = catalog()
        data['gpus'].append(dict(data['gpus'][0], name='Other'))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            u.validate(data)
        data['gpus'][1]['id'] = 'gpu-b'
        self.assertEqual(u.validate(data), 2)

    def test_fresh_cache(self):
        os.utime(self.path, (self.now-7*86400+1,)*2)
        self.assertEqual(u.refresh(self.path), (1, 'cached'))
        self.download.assert_not_called()

    def test_expiry_boundary(self):
        os.utime(self.path, (self.now-7*86400,)*2)
        self.serve(self.new)
        self.assertEqual(u.refresh(self.path), (1, 'updated'))
        self.assertEqual(self.path.read_bytes(), self.new)

    def test_future_timestamp(self):
        os.utime(self.path, (self.now+1,)*2)
        self.serve(self.new)
        self.assertEqual(u.refresh(self.path), (1, 'updated'))

    def test_invalid_fresh_cache(self):
        self.path.write_bytes(b'bad json')
        os.utime(self.path, (self.now,)*2)
        self.serve(self.new)
        self.assertEqual(u.refresh(self.path), (1, 'updated'))

    def test_missing_cache(self):
        self.path.unlink()
        self.serve(self.new)
        self.assertEqual(u.refresh(self.path), (1, 'updated'))
        self.assertEqual(self.path.read_bytes(), self.new)

    def test_download_limit(self):
        with patch.object(u, 'LIMIT', len(self.new)):
            self.serve(self.new + b' ')
            with self.assertRaisesRegex(ValueError, 'size limit'):
                u.refresh(self.path, force=True)
            self.preserved()
            self.serve(self.new)
            self.assertEqual(u.refresh(self.path, force=True), (1, 'updated'))

    def test_bounded_read(self):
        response = unittest.mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = self.new
        self.download.side_effect = None
        self.download.return_value = response
        u.refresh(self.path, force=True)
        response.read.assert_called_once_with(u.LIMIT+1)
        self.assertEqual(self.download.call_args.kwargs['timeout'], 30)

    def test_bad_downloads_preserve_snapshot(self):
        duplicate = catalog()
        duplicate['gpus'] *= 2
        for raw in (b'', b'{', b'\xff', encode(dict(catalog(), gpus=[])), encode(duplicate), encode(dict(catalog(), schema_version=2))):
            with self.subTest(raw=raw):
                self.serve(raw)
                with self.assertRaises(ValueError):
                    u.refresh(self.path, force=True)
                self.preserved()

    def test_offline_expired_snapshot(self):
        self.download.side_effect = URLError('offline')
        with self.assertRaises(OSError):
            u.refresh(self.path, max_age=0)
        self.preserved()

    def test_atomic_replace(self):
        self.serve(self.new)
        replace = os.replace
        def inspect(source, destination):
            self.assertEqual(source.parent, self.path.parent)
            self.assertEqual(source.read_bytes(), self.new)
            self.assertEqual(destination.read_bytes(), self.old)
            replace(source, destination)
        with patch.object(u.os, 'replace', side_effect=inspect) as mocked:
            self.assertEqual(u.refresh(self.path, force=True), (1, 'updated'))
            mocked.assert_called_once()
        self.assertEqual(self.path.read_bytes(), self.new)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_write_failures(self):
        for operation in ('fsync', 'replace'):
            with self.subTest(operation=operation):
                self.serve(self.new)
                with patch.object(u.os, operation, side_effect=OSError('synthetic failure')):
                    with self.assertRaises(OSError):
                        u.refresh(self.path, force=True)
                self.preserved()
