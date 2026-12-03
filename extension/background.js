// askTube background service worker (MV3).
// Clicking the toolbar action opens the side panel next to the video.

try {
  if (chrome.sidePanel && chrome.sidePanel.setPanelBehavior) {
    chrome.sidePanel
      .setPanelBehavior({ openPanelOnActionClick: true })
      .catch(() => {});
  }
} catch (e) {
  // Older Chrome without the side-panel API: the panel can still be opened
  // manually from the toolbar menu.
}
