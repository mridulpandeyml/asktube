# Chrome Web Store listing

Copy/paste these into the developer console. Keep the short description under
132 characters.

## Item name

askTube - YouTube AI

## Short description

Ask any question about the YouTube video you are watching and get answers with
clickable timestamp citations.

## Detailed description

askTube turns any YouTube video into a searchable knowledge base.

Ask a question in the side panel and get an answer grounded in the video's
transcript, with citations that jump straight to the relevant moment.

**Two answer modes**
- **Transcript-grounded** - answers strictly from what the video says, and says
  so when the transcript does not cover the question.
- **Deep explanation** - starts from the transcript and adds general knowledge
  to explain concepts more deeply.

**Built for following along**
- Clickable timestamp chips and source excerpts seek the video.
- Follow-up questions keep the conversation context.
- Chat history is kept per video on your device.
- Index status shows whether the video is ready.

**How it works**
The extension sends your question and the current video ID to the askTube
backend you configure. The backend fetches the public transcript, retrieves the
most relevant excerpts, and asks Google Gemini for an answer with citations.
No account is required.

**Requirements**
- A running askTube backend (self-hosted; see the project README).
- The backend URL is set at build time and can be changed in Settings.

askTube is not affiliated with YouTube or Google.

## Category

Productivity

## Language

English

## Permission justifications

| Permission | Why it is needed |
|---|---|
| `sidePanel` | Show the chat next to the video instead of a popup. |
| `storage` | Save the backend URL, answer mode and per-video chat history locally. |
| `tabs` | Find the active YouTube tab and send it the "seek to timestamp" command. |
| `https://www.youtube.com/*` | Detect the current video and control the player. |
| `https://api.example.com/*` | Send questions to your askTube backend. |

Replace `api.example.com` with your deployed backend host.

## Single purpose

Answer questions about the YouTube video currently being watched, with timestamp
citations.

## Remote code

No. All JavaScript is packaged in the extension; nothing is fetched and executed
at runtime.

## Data usage disclosures

- **Website content:** yes - the current video ID/title and the video's public
  transcript (via the backend).
- **User-provided content:** yes - the questions you type.
- **Personally identifiable information:** no.
- **Health, financial, authentication, personal communications, location:** no.
- **Web history:** no (only the current page's video ID is used).
- **Sold to third parties:** no.
- **Used for unrelated purposes:** no.
- **Used to determine creditworthiness:** no.

The backend sends the question and relevant transcript excerpts to Google Gemini
to generate the answer.
