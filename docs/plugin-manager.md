# Plugin Manager

Open the **Plugins** tab in the EasyDiffusion interface to manage optional bundled plugins. The catalog, preference handling and checkbox renderer are in `ui/media/js/local-plugin-preferences.js`.

Preferences use the existing browser storage key `easy-diffusion-enabled-local-plugins-v1` and defaults-version migration. They are local to the browser profile and origin, not server-wide settings.

- Changes are saved automatically. Search matches plugin names and IDs.
- Image Modifiers (show/hide) changes visibility without clearing selections.
- Enabling optional plugins uses the existing script loader. Disabling an already-loaded plugin requires reloading to remove its hooks.
- Plugin preferences do not override server-side kiosk restrictions.

The existing interface is the reference for the direct C++ port. Backend migration does not authorize a separate interface or a redesign.

Run `python -m unittest discover -s scripts -p test_ui_plugin_integration.py` to check bundled plugin integration.
