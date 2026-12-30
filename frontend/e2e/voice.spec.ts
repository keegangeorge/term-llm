import { expect, test } from '@playwright/test';

test('records, transcribes, and leaves voice text in the draft', async ({ page }) => {
  await page.addInitScript(() => {
    const mediaTrack = Object.assign(new EventTarget(), { stop() {} });
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: async () => ({ getTracks: () => [mediaTrack] }) },
    });
    class Recorder extends EventTarget {
      static isTypeSupported(type: string) {
        return type.startsWith('audio/mp4') || type.startsWith('audio/webm');
      }
      state: RecordingState = 'inactive';
      mimeType: string;
      constructor(_: MediaStream, options?: MediaRecorderOptions) {
        super();
        this.mimeType = options?.mimeType || 'audio/mp4';
      }
      start() {
        this.state = 'recording';
      }
      requestData() {
        this.dispatchEvent(
          new BlobEvent('dataavailable', {
            data: new Blob(['voice'], { type: this.mimeType }),
          }),
        );
      }
      stop() {
        this.state = 'inactive';
        setTimeout(() => this.dispatchEvent(new Event('stop')), 0);
      }
    }
    Object.defineProperty(window, 'MediaRecorder', { configurable: true, value: Recorder });
  });
  await page.route('**/v1/transcribe', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: '{"text":"webkit voice"}',
    }),
  );
  await page.goto('./');
  const voiceButton = page.locator('#voiceBtn');
  await expect(voiceButton).toBeVisible();
  await expect(voiceButton).toBeEnabled();
  await voiceButton.click();
  await expect(page.locator('#voiceStatus')).toContainText('Recording');
  await page.locator('#voiceStatus').getByRole('button', { name: 'Stop', exact: true }).click();
  await expect(page.locator('#voiceStatus')).toContainText('Transcription inserted');
  await expect(page.locator('#promptInput')).toHaveValue('webkit voice');
  await expect(page.locator('#voiceStatus')).toBeHidden();
  await expect(voiceButton).toBeEnabled();
});

test('Live camera sharing is opt-in and stops without ending voice', async ({ page }) => {
  await page.addInitScript(() => {
    const tracks: MediaStreamTrack[] = [];
    Object.assign(window, { liveTracks: tracks });
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      const stream = new MediaStream();
      if (constraints?.audio) {
        const mic = new AudioContext().createMediaStreamDestination();
        stream.addTrack(mic.stream.getAudioTracks()[0]);
      }
      if (constraints?.video) {
        const canvas = document.createElement('canvas');
        canvas.width = 640;
        canvas.height = 360;
        const ctx = canvas.getContext('2d')!;
        const camera = canvas.captureStream();
        ctx.fillStyle = '#17495c';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = 'white';
        ctx.font = 'bold 42px sans-serif';
        ctx.fillText('Synthetic camera', 130, 195);
        stream.addTrack(camera.getVideoTracks()[0]);
      }
      tracks.push(...stream.getTracks());
      return stream;
    };
    // Keep negotiation independent of the Chromium build's bundled codecs.
    Object.defineProperty(RTCRtpSender, 'getCapabilities', {
      value: () => ({ codecs: [{ mimeType: 'video/H264' }] }),
    });
    class Peer {
      iceGatheringState = 'complete';
      createDataChannel() {
        return Object.assign(new EventTarget(), { close() {} });
      }
      addTrack() {}
      addTransceiver() {
        return { currentDirection: 'sendonly', sender: { async replaceTrack() {} } };
      }
      async createOffer() {
        return { sdp: 'offer' };
      }
      async setLocalDescription() {}
      async setRemoteDescription() {}
      close() {}
    }
    Object.assign(window, { RTCPeerConnection: Peer });
  });
  await page.route('**/v1/sessions', (route) =>
    route.fulfill({ json: { session: { id: 'chat', title: 'Camera test' } } }),
  );
  await page.route('**/v1/capabilities', (route) =>
    route.fulfill({
      json: { live: { enabled: true, provider: 'openai', video: true } },
    }),
  );
  await page.route('**/v1/live/sessions', (route) =>
    route.fulfill({ json: { live_id: 'call', session_id: 'chat', sdp: 'answer' } }),
  );
  await page.route('**/v1/live/sessions/call/events*', (route) =>
    route.fulfill({
      contentType: 'text/event-stream',
      body: 'id: 1\nevent: live.started\ndata: {}\n\n',
    }),
  );
  await page.route('**/v1/live/sessions/call', (route) =>
    route.fulfill({ json: { live_id: 'call' } }),
  );

  await page.goto('./');
  const tracks = () =>
    page.evaluate(() =>
      (window as typeof window & { liveTracks: MediaStreamTrack[] }).liveTracks.map(
        (t) => `${t.kind}:${t.readyState}`,
      ),
    );
  const start = page.getByRole('button', { name: 'Start live voice' });
  const live = page.getByRole('region', { name: 'Live voice' });
  const share = live.getByRole('button', { name: 'Share camera' });
  const preview = live.getByLabel('Camera preview');

  await start.click();
  await expect(share).toBeVisible();
  expect(await tracks()).toEqual(['audio:live']);

  await share.click();
  await expect(preview).toBeVisible();
  await expect(preview).toHaveJSProperty('videoWidth', 640);
  await expect(live).toContainText('Sharing camera with OpenAI');

  await live.getByRole('button', { name: 'Stop sharing' }).click();
  await expect(preview).toBeHidden();
  await expect(live).toContainText('Listening');
  expect(await tracks()).toEqual(['audio:live', 'video:ended']);

  await live.getByRole('button', { name: 'End call' }).click();
  await expect(live).toBeHidden();
  await expect(start).toBeVisible();
  expect(await tracks()).toEqual(['audio:ended', 'video:ended']);
});
