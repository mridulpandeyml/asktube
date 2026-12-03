# askTube Privacy Policy

_Last updated: 2026-12-02_

askTube is a Chrome extension that answers questions about the YouTube video you
are watching. This policy explains what data is processed and where it goes.

## Data processed

- The **video ID and title** of the YouTube page you are on.
- The **questions** you type in the side panel.
- **Chat history**, stored locally in your browser (`chrome.storage.local`) and
  never uploaded as a history.
- The video's **public transcript**, fetched by the askTube backend.

## Where data goes

- Your question and the current video ID are sent to the **askTube backend URL
  configured in the extension** (default: `https://api.example.com`).
- The backend retrieves relevant transcript excerpts and sends them, together
  with your question, to **Google Gemini** to generate an answer.
- The backend stores indexed transcripts in its vector database so future
  questions are fast. The backend operator can delete an index at any time.

## What we do not do

- No user accounts, analytics, advertising or tracking.
- No selling or sharing of personal data with third parties for their own use.
- No access to your browsing history beyond the current YouTube video ID.

## Retention

- Chat history stays in your browser until you clear the extension's data.
- Backend indexes are retained until the operator deletes them
  (`DELETE /api/videos/{video_id}/index`).

## Security

- Traffic between the extension and the backend uses HTTPS.
- The Gemini API key is stored only on the backend, never in the extension.

## Contact

Questions about this policy: **you@example.com**

---

Host this page at a public URL (for example GitHub Pages) and enter that URL in
the Chrome Web Store listing's **Privacy policy** field.
