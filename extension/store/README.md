# Publishing askTube to the Chrome Web Store

## 1. Package the extension

The store build must point at your hosted backend (HTTPS), so the packaging
script rewrites `host_permissions` and the panel's default backend URL:

```bash
python -m scripts.package_extension --base-url https://api.example.com
# -> dist/asktube-extension-1.0.0.zip
```

Optional: `--version 1.0.1` to bump, `--output path/to.zip` to choose the file.

The zip contains only runtime files (`manifest.json`, JS/CSS/HTML, icons) - not
this `store/` folder or the README.

## 2. One-time setup

1. Create a Chrome Web Store developer account (one-time fee) at
   <https://chrome.google.com/webstore/devconsole>.
2. Verify your contact email.
3. Host `privacy-policy.md` at a public URL (GitHub Pages, your site) and keep
   that URL for the listing.

## 3. Upload

1. Developer console -> **New item** -> upload the zip.
2. **Store listing**: use the text in `listing.md`.
3. **Graphics**:
   - Store icon: `extension/icons/icon128.png` (128x128).
   - At least one screenshot, 1280x800 or 640x400. Capture the side panel next
     to a real video (open the panel, ask a question, show the citations).
   - Optional promo tile 440x280.
4. **Privacy practices**: justify the permissions (see `listing.md`) and declare
   the data usage. Remote code: **none**.
5. **Distribution**: public or unlisted, choose regions.
6. Submit for review (usually a few days).

## 4. After approval

- Publishing a new backend URL requires a new package + version bump.
- Update the version in `extension/manifest.json` or pass `--version` to the
  packaging script.
- Re-test the published item against the live backend.

## Review tips

- Keep the single purpose clear and match the listing text.
- Request only the permissions you use (the packaged manifest drops localhost).
- The privacy policy must match the extension's actual behavior.
- No remote code: everything is packaged.
- **Name:** using "YouTube" in the item name can trigger a branding review.
  Consider a neutral name such as "askTube - AI Video Q&A" and mention YouTube
  only in the description ("works on YouTube"). This is optional; the current
  manifest uses "askTube - YouTube AI".

## Checklist

- [ ] Backend reachable at `https://api.example.com/api/health` with
      `gemini_configured: true`
- [ ] Zip built with the production base URL
- [ ] `you@example.com` in `privacy-policy.md` replaced with a real contact
- [ ] Privacy policy hosted at a public URL
- [ ] Icons and at least one screenshot uploaded
- [ ] Permission justifications filled in
- [ ] Version bumped since the last submission
