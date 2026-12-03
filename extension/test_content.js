// Smoke tests for content.js (run: node extension/test_content.js).
// Loads the real script with browser/chrome APIs stubbed, then asserts the
// video-ID parser, title cleanup and seek logic behave.

const fs = require("fs");
const path = require("path");
const vm = require("vm");

let failures = 0;

function assertEqual(actual, expected, label) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a === e) {
    console.log(`  ok  ${label}`);
  } else {
    failures += 1;
    console.error(`FAIL  ${label}: expected ${e}, got ${a}`);
  }
}

const SOURCE = fs.readFileSync(path.join(__dirname, "content.js"), "utf8");

function makeSandbox(href) {
  const video = { currentTime: 0, play: () => Promise.resolve() };
  const sentMessages = [];
  const sandbox = {
    URL,
    Number,
    console,
    setInterval: () => 0, // no timers in tests
    window: { location: { href }, addEventListener: () => {} },
    document: {
      title: "Some Video - YouTube",
      querySelector: (sel) => (sel === "video" ? video : null),
    },
    chrome: {
      runtime: {
        sendMessage: (msg) => {
          sentMessages.push(msg);
          return Promise.resolve();
        },
        onMessage: { addListener: () => {} },
      },
    },
  };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(SOURCE, sandbox);
  return { sandbox, video, sentMessages };
}

function run(sandbox, expression) {
  return vm.runInContext(expression, sandbox);
}

// --- extractVideoId ---
console.log("extractVideoId");
{
  const cases = [
    ["https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"],
    ["https://youtu.be/dQw4w9WgXcQ?t=19", "dQw4w9WgXcQ"],
    ["https://www.youtube.com/shorts/abc12345678", "abc12345678"],
    ["https://www.youtube.com/embed/abc12345678", "abc12345678"],
    ["https://m.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"],
    ["https://www.youtube.com/", null],
    ["https://example.com/watch?v=dQw4w9WgXcQ", null],
    ["https://www.youtube.com/watch?v=short", null], // too short
  ];
  for (const [href, expected] of cases) {
    const { sandbox } = makeSandbox(href);
    assertEqual(
      run(sandbox, `extractVideoId(${JSON.stringify(href)})`),
      expected,
      href
    );
  }
}

// --- getTitle strips the YouTube suffix ---
console.log("getTitle");
{
  const { sandbox } = makeSandbox("https://www.youtube.com/watch?v=x");
  assertEqual(run(sandbox, "getTitle()"), "Some Video", "strips ' - YouTube'");
}

// --- seekTo sets currentTime and plays ---
console.log("seekTo");
{
  const { sandbox, video } = makeSandbox(
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  );
  assertEqual(run(sandbox, "seekTo(42.5)"), true, "returns true for a valid time");
  assertEqual(video.currentTime, 42.5, "seeks the <video> element");
  assertEqual(run(sandbox, "seekTo(-10)"), true, "negative time clamps");
  assertEqual(video.currentTime, 0, "clamped to 0");
  assertEqual(run(sandbox, "seekTo('nonsense')"), false, "rejects non-numeric");
}

// --- notifyIfChanged announces the video to the side panel ---
console.log("notifyIfChanged");
{
  const { sandbox, sentMessages } = makeSandbox(
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  );
  assertEqual(sentMessages.length, 1, "announced on load");
  assertEqual(sentMessages[0].type, "ASKTUBE_VIDEO", "message type");
  assertEqual(sentMessages[0].video_id, "dQw4w9WgXcQ", "carries the video ID");
  assertEqual(sentMessages[0].title, "Some Video", "carries the title");
  run(sandbox, "notifyIfChanged()");
  assertEqual(sentMessages.length, 1, "does not re-announce the same video");
}

// --- extractPlayerResponse parses embedded JSON ---
console.log("extractPlayerResponse");
{
  const { sandbox } = makeSandbox("https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  const html =
    '<script>var ytInitialPlayerResponse = {"videoDetails":{"title":"Hi {there}"},"captions":{"playerCaptionsTracklistRenderer":{"captionTracks":[]}}};</script>';
  const parsed = run(
    sandbox,
    `extractPlayerResponse(${JSON.stringify(html)})`
  );
  assertEqual(parsed.videoDetails.title, "Hi {there}", "handles braces in strings");
  assertEqual(
    run(sandbox, `extractPlayerResponse("no player here")`),
    null,
    "returns null when missing"
  );
}

// --- selectCaptionTrack prefers manual English ---
console.log("selectCaptionTrack");
{
  const { sandbox } = makeSandbox("https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  const tracks = JSON.stringify([
    { languageCode: "es", baseUrl: "https://youtube.com/es" },
    { languageCode: "en", kind: "asr", baseUrl: "https://youtube.com/en-asr" },
    { languageCode: "en-US", baseUrl: "https://youtube.com/en-manual" },
  ]);
  const chosen = run(sandbox, `selectCaptionTrack(${tracks})`);
  assertEqual(chosen.baseUrl, "https://youtube.com/en-manual", "picks manual English");
}

// --- parseJson3Transcript converts ms events into segments ---
console.log("parseJson3Transcript");
{
  const { sandbox } = makeSandbox("https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  const payload = JSON.stringify({
    events: [
      { tStartMs: 1500, dDurationMs: 2500, segs: [{ utf8: "Hello " }, { utf8: "world\n" }] },
      { tStartMs: 4000, dDurationMs: 1000, segs: [{ utf8: "   " }] },
    ],
  });
  const segs = run(sandbox, `parseJson3Transcript(${payload})`);
  assertEqual(
    segs,
    [{ text: "Hello world", start: 1.5, duration: 2.5, end: 4 }],
    "normalizes text and timestamps"
  );
}

if (failures > 0) {
  console.error(`\n${failures} test(s) failed`);
  process.exit(1);
}
console.log("\nAll content.js tests passed");
