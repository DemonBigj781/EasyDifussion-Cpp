# Native gallery ownership (Linux)

The standalone `ed_native_gallery` library supplies account-partitioned
storage, trusted-principal policy, gallery route matching for both aliases,
and an output ticket for persistent render/filter results. It is not mounted
by the current Python app and does not hold bearer tokens or create browser
sessions. The native HTTP host must supply verified session/kiosk state, path
canonicalization, serialization, the thumbnail encoder, and fresh
authorization at publication. A response status of zero permits the host to
continue only for routes outside this component's owned namespaces.

Use an operator-created absolute gallery root in a private directory writable
owned by and accessible only to the service account (mode 0700). Run a single writer instance per root. Directory-handle-relative I/O prevents traversal
and symlink following inside account storage. The Linux build needs
`renameat2(RENAME_NOREPLACE)` on the gallery filesystem. Never mount this root
as static content. Completed images and imports are published atomically;
temporary in-progress files are not served. The service has no light-weight
or compatibility bypass for thumbnails or imported images.

The standalone tests use disposable directories, trusted principals, a fake
thumbnail encoder and a mock result producer. They do not claim HTTP,
browser-cookie, real codec, encrypted gallery, or end-to-end render parity.
Keep the production Python gallery active until native authentication,
temporary delivery, encrypted storage and existing user migration are wired
and verified.

```sh
cmake -S source/RestAPI.cpp/gallery -B build/native-gallery
cmake --build build/native-gallery
ctest --test-dir build/native-gallery --output-on-failure
```
