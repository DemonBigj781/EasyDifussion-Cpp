# Anonymous encrypted image results

The website generates a private per-render key automatically for anonymous
and signed-in image renders. API clients without a request key can still use
the existing unencrypted, temporary stream. Demo and developer mode do not
automatically use the encrypted path.

1. Generate a fresh random 32-byte key, for example with Python's
   secrets.token_urlsafe(32), and retain it locally. Send its unpadded
   base64url representation (43 characters), not a password or account token.
2. POST /auth/anonymous with Origin set to the service's exact origin.
   Retain the anonymous session cookie for the next step. No account or
   browser is necessary.
3. POST the normal JSON render parameters to /render with the session cookie
   and X-Render-Request-Key header. Use HTTPS remotely; direct loopback is
   allowed. HTTP 202 returns status, a generation UUID and a result URL.
4. GET /image/result/<uuid>.enc without the key or cookie. HTTP 425 means
   pending (honor Retry-After); 409 means the render produced no retrievable
   image; 404 means the UUID is missing or expired.
5. HTTP 200 returns an attachment named <uuid>.enc. The first 12 bytes are
   the nonce; the remainder is AES-256-GCM ciphertext with its authentication
   tag. Decrypt using the original 32-byte key and associated data consisting
   of the ASCII string "EasyDiffusion anonymous PNG v1:" immediately followed
   by the exact UUID. The result is the last image as a metadata-free PNG.

Anonymous cURL results stay encrypted in generator memory for five minutes from
completion; polling does not renew the window. No gallery file is created. A restart
invalidates pending UUIDs and results. Anyone with the UUID can download
ciphertext but cannot decrypt it without the key. Do not log the request
key header at a reverse proxy.

## Browser and signed-in storage

The browser stores the decrypted image, its request key and readable render
metadata in IndexedDB with no automatic expiry. Metadata is exportable as
readable JSON; input image payloads are not metadata. After the IndexedDB
transaction commits, the browser acknowledges receipt, and the server removes
the temporary delivery copy. A missed acknowledgement falls back to the
five-minute expiry. This does not remove a signed-in encrypted archive.
Deleting browser data can permanently remove the local copies and keys.

A signed-in browser also sends X-Render-Wrapped-Key. It contains the per-image
key wrapped using an account-scoped master key retained in the browser. It is
unpadded base64url of a 12-byte random nonce followed by AES-256-GCM ciphertext
with its tag. The wrap associated data is the ASCII string
"EasyDiffusion wrapped render key v1". The master key is not sent to the server.
The per-image key is transiently available to the generation process so it can
encrypt the render. This is encryption at rest, not protection from a live
compromised generator or malicious same-origin code.

A signed-in result directory contains <uuid>.enc and <uuid>.json. The sidecar
contains only a version, UUID, wrapped key and base64 encrypted metadata.
The encrypted metadata uses the same nonce-first layout, with associated data
equal to the ASCII string "EasyDiffusion account metadata v1:" followed by
the UUID. The save path does not write a clear image, clear per-image key, or
uncensored prompt. Unkeyed image requests and keyed requests without a wrapped
account key do not create account image files. The account archive remains
available after the five-minute result URL expires, through the owner-only
account gallery. Automatic cross-browser owner key recovery is not implemented.

## Global administrator gallery (optional escrow)

Configure EASY_DIFFUSION_ADMIN_GALLERY_PUBLIC_KEY_FILE with the absolute path
to a 2048-4096 bit RSA SPKI public PEM. Generate and retain the corresponding
PKCS#8 private PEM off the server. New signed-in archive sidecars then contain
an admin_key_id fingerprint and a separate RSA-OAEP-SHA256 wrapped render key.
Archives created without this setting cannot be unlocked with the admin key
retroactively. Preserve the corresponding private keys when rotating.

Only an account with administrator role can use the Global Gallery. The
listing is ciphertext-only by default. In the gallery, choose the private PEM
to import it into that browser tab (it is not uploaded), then explicitly
unlock a specific result. Decrypted images and prompts are not returned to
the server or sent to AI tools. Anonymous renders are never written to the
global gallery, regardless of the admin key setting.
