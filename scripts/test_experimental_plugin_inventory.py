"""Isolated tests for the opt-in nested inventory keeping legacy discovery intact."""
import ast
import os
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))

from easydiffusion.plugin_inventory import add_nested_ui_plugins


class PluginInventory(unittest.TestCase):
    def test_nested_discovery_stays_inside_registered_roots(self):
        with tempfile.TemporaryDirectory() as path:
            temp = Path(path)
            core, user, outside = (temp / name for name in ("core", "user", "outside"))
            for root in (core, user, outside):
                (root / "sub").mkdir(parents=True)
            for path in (core / 'flat.plugin.js', user / 'user.plugin.js', core / 'sub/Space name.plugin.js',
                         user / 'sub/user nested.plugin.js', outside / 'sub/private.plugin.js',
                         core / 'sub/style.css'):
                path.touch()
            (core / 'redirect').symlink_to(outside, target_is_directory=True)
            (core / 'sub/link.plugin.js').symlink_to(outside / 'sub/private.plugin.js')
            sources = [(core, 'core'), (user, 'user'), (outside, 'unknown')]

            # Run the actual legacy function in isolation with test paths.
            tree = ast.parse((ROOT / 'ui/easydiffusion/app.py').read_text())
            legacy_def = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'getUIPlugins')
            scope = {'os': os, 'UI_PLUGINS_SOURCES': sources[:2]}
            exec(compile(ast.Module(body=[legacy_def], type_ignores=[]), '<legacy plugin discovery>', 'exec'), scope)
            expected = ['/plugins/core/flat.plugin.js', '/plugins/user/user.plugin.js']
            legacy = scope['getUIPlugins']()
            self.assertEqual(legacy, expected)
            public = add_nested_ui_plugins(legacy, sources)
            self.assertEqual(public, expected + ['/plugins/core/sub/Space%20name.plugin.js'])
            self.assertEqual(add_nested_ui_plugins(legacy, sources, include_user=True),
                             public + ['/plugins/user/sub/user%20nested.plugin.js'])
            self.assertEqual(legacy, expected, 'Experimental listing may not mutate the legacy result')

    def test_real_route_wrapper_retains_legacy_dispatch_and_enforces_scope(self):
        tree = ast.parse((ROOT / 'ui/easydiffusion/server.py').read_text())
        actual = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == 'read_web_data')
        actual.decorator_list = []
        with tempfile.TemporaryDirectory() as path:
            core, user = (Path(path) / name for name in ('core', 'user'))
            for folder in (core, user):
                (folder / 'nested').mkdir(parents=True)
                (folder / 'nested' / 'active.plugin.js').touch()
            kiosk = SimpleNamespace(active=False)
            kiosk.enabled = lambda: kiosk.active
            legacy = object()
            calls = []
            def legacy_dispatch(key, **kwargs):
                calls.append((key, kwargs))
                return legacy
            scope = {
                'Request': object, 'kiosk': kiosk, 'NOCACHE_HEADERS': {},
                'JSONResponse': lambda body, headers: body,
                'app': SimpleNamespace(getUIPlugins=lambda: ['/plugins/core/legacy.plugin.js'],
                                       UI_PLUGINS_SOURCES=[(core, 'core'), (user, 'user')]),
                'read_web_data_internal': legacy_dispatch,
            }
            exec(compile(ast.Module(body=[actual], type_ignores=[]), '<plugin route>', 'exec'), scope)
            read = scope['read_web_data']
            guest = SimpleNamespace(state=SimpleNamespace())
            member = SimpleNamespace(state=SimpleNamespace(user={'id': 1}))
            self.assertIs(read(guest, 'ui_plugins', scan_for_malicious=False), legacy)
            self.assertIs(read(member, 'models', include_nested=True), legacy)
            self.assertEqual(calls, [('ui_plugins', {'scan_for_malicious': False}),
                                     ('models', {'scan_for_malicious': True})])
            public = ['/plugins/core/legacy.plugin.js', '/plugins/core/nested/active.plugin.js']
            self.assertEqual(read(guest, 'ui_plugins', include_nested=True), public)
            self.assertEqual(read(member, 'ui_plugins', include_nested=True),
                             public + ['/plugins/user/nested/active.plugin.js'])
            kiosk.active = True
            self.assertEqual(read(member, 'ui_plugins', include_nested=True), public)


if __name__ == "__main__":
    unittest.main()
