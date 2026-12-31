import { convertServerMessages } from '../domain/transcript';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/preact';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { StoreContext } from '../app/context';
import type { Message } from '../domain/types';
import { AppStore } from '../stores/app-store';
import { testConfig, testSession } from '../stores/store-test-fixtures';
import { Transcript } from './Transcript';

const stores: AppStore[] = [];
afterEach(() => {
  stores.splice(0).forEach((store) => store.dispose());
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function setup(olderTranscriptAnchors: number[] = [1]) {
  const store = new AppStore(testConfig);
  stores.push(store);
  store.sessions.value = [
    testSession({
      transcriptRev: 7,
      messageBodiesRev: 7,
      olderTranscriptAnchors,
      messages: [
        {
          id: 'current',
          durableRowId: 3,
          serverSeq: 2,
          role: 'user',
          content: 'Current question',
          created: 1,
        },
      ],
    }),
  ];
  store.activeSessionId.value = 's1';
  store.draftActive.value = false;
  store.endpoints.transcriptBodies = vi.fn(async () => ({
    rev: 7,
    messages: [
      { id: 1, sequence: 0, role: 'user', parts: [{ type: 'text', text: 'First question' }] },
      { id: 2, sequence: 1, role: 'assistant', parts: [{ type: 'text', text: 'First answer' }] },
    ],
  }));
  return store;
}

function mount(store: AppStore) {
  return render(
    <StoreContext.Provider value={store}>
      <Transcript />
    </StoreContext.Provider>,
  );
}

describe('infinite transcript scroll', () => {
  it('preserves intervening scroll while prepended Markdown settles in batches', async () => {
    let resize!: () => void;
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(private callback: ResizeObserverCallback) {}
        observe(target: Element) {
          if (target.id === 'messages')
            resize = () => this.callback([], this as unknown as ResizeObserver);
        }
        disconnect() {}
        unobserve() {}
      },
    );
    const store = setup();
    const { container } = mount(store);
    const viewport = container.querySelector<HTMLElement>('#chatScroll')!;
    const row = container.querySelector<HTMLElement>('[data-message-id="current"]')!;
    const pending = document.createElement('div');
    pending.className = 'markdown-body';
    pending.setAttribute('aria-busy', 'true');
    viewport.prepend(pending);
    viewport.scrollTop = 100;
    let growth = 0;
    vi.spyOn(row, 'getBoundingClientRect').mockImplementation(() => {
      const top =
        (store.activeSession.value!.messages.length > 1 ? 450 : 150) + growth - viewport.scrollTop;
      return { top, bottom: top + 100 } as DOMRect;
    });
    fireEvent.wheel(viewport, { deltaY: -100 });
    await screen.findByText('First question');
    expect(viewport.scrollTop).toBe(400);
    viewport.scrollTop -= 120;
    growth += 800;
    resize();
    expect(viewport.scrollTop).toBe(1080);
    growth += 400;
    pending.removeAttribute('aria-busy');
    resize();
    expect(viewport.scrollTop).toBe(1480);
    growth += 10;
    resize();
    expect(viewport.scrollTop).toBe(1480);
  });

  it('keeps a reader in a live answer in place when the handover briefing is inserted above', async () => {
    const store = setup([]);
    const session = store.activeSession.value!;
    const row = (id: string, role: Message['role'], extra: Partial<Message> = {}): Message => ({
      id,
      role,
      content: id,
      created: 1,
      ...extra,
    });
    const swap = (swapStatus: string) =>
      row('swap', 'model-swap', {
        boundaryId: 'resp:model-swap',
        swapStatus,
        swapStrategy: 'handover',
        fromModel: 'old',
        toModel: 'new',
      });
    const trigger = row('trigger', 'user', { durableRowId: 4 });
    // A live answer has no stored row, and gets a new ID when it is stored.
    const show = (messages: Message[]) => {
      store.sessions.value = [{ ...session, messages }];
    };
    show([trigger, swap('started'), row('live', 'assistant')]);
    const { container } = mount(store);
    const viewport = container.querySelector<HTMLElement>('#chatScroll')!;
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement,
    ) {
      const id = this.dataset.messageId;
      if (!id) return { top: 0, bottom: 500, height: 500 } as DOMRect;
      const briefing = container.querySelector('[data-message-id="briefing"]') ? 110 : 0;
      const [start, height] =
        id === 'briefing' ? [0, 110] : id === 'trigger' ? [briefing, 50] : [briefing + 100, 5000];
      return {
        top: start - viewport.scrollTop,
        bottom: start + height - viewport.scrollTop,
        height,
      } as DOMRect;
    });
    viewport.scrollTop = 2000;
    fireEvent.wheel(viewport, { deltaY: -100 });
    act(() =>
      show([
        row('briefing', 'user', { durableRowId: 8 }),
        trigger,
        swap('succeeded'),
        row('stored', 'assistant', { durableRowId: 6 }),
      ]),
    );
    expect(viewport.scrollTop).toBe(2110);
  });

  it('loads older server bodies on intersection without requiring a click', async () => {
    let callback!: IntersectionObserverCallback;
    const disconnect = vi.fn();
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        constructor(handler: IntersectionObserverCallback) {
          callback = handler;
        }
        observe = vi.fn();
        disconnect = disconnect;
      },
    );
    const store = setup();
    const { container } = mount(store);
    await waitFor(() => expect(callback).toBeTypeOf('function'));
    act(() =>
      callback([{ isIntersecting: true } as IntersectionObserverEntry], {} as IntersectionObserver),
    );
    expect(store.endpoints.transcriptBodies).not.toHaveBeenCalled();
    // A visible sentinel must not unpin a newly opened transcript. User intent arms it.
    fireEvent.wheel(container.querySelector('#chatScroll')!, { deltaY: -100 });
    act(() =>
      callback([{ isIntersecting: true } as IntersectionObserverEntry], {} as IntersectionObserver),
    );
    await screen.findByText('First question');
    expect(screen.queryByRole('button', { name: 'Load earlier messages' })).not.toBeInTheDocument();
    expect(disconnect).toHaveBeenCalled();
  });

  it('loads on scroll without IntersectionObserver and preserves the visible row position', async () => {
    vi.stubGlobal('IntersectionObserver', undefined);
    const store = setup();
    const { container } = mount(store);
    const viewport = container.querySelector<HTMLElement>('#chatScroll')!;
    Object.defineProperties(viewport, {
      clientHeight: { configurable: true, value: 400 },
      scrollHeight: { configurable: true, value: 2000 },
    });
    viewport.scrollTop = 100;
    const row = container.querySelector<HTMLElement>('[data-message-id="current"]')!;
    vi.spyOn(row, 'getBoundingClientRect').mockImplementation(
      () =>
        ({
          top: store.activeSession.value!.messages.length > 1 ? 350 : 50,
          bottom: store.activeSession.value!.messages.length > 1 ? 450 : 150,
        }) as DOMRect,
    );
    fireEvent.wheel(viewport, { deltaY: -100 });
    fireEvent.scroll(viewport);
    await screen.findByText('First question');
    expect(viewport.scrollTop).toBe(400);
  });

  it('exposes a retry button and does not retry failures on every scroll', async () => {
    const store = setup();
    const fetch = store.endpoints.transcriptBodies;
    store.endpoints.transcriptBodies = vi.fn(async () => {
      throw new Error('offline');
    });
    const { container } = mount(store);
    fireEvent.click(screen.getByRole('button', { name: 'Load earlier messages' }));
    const retry = await screen.findByRole('button', {
      name: 'Couldn’t load earlier messages. Retry',
    });
    fireEvent.scroll(container.querySelector('#chatScroll')!);
    expect(store.endpoints.transcriptBodies).toHaveBeenCalledOnce();
    store.endpoints.transcriptBodies = fetch;
    fireEvent.click(retry);
    await screen.findByText('First question');
  });

  it('automatically reveals locally windowed turns without a server request', async () => {
    const store = setup([]);
    store.sessions.value = [
      testSession({
        messages: Array.from({ length: 100 }, (_, index) => ({
          id: `user-${index}`,
          role: 'user',
          content: `Question ${index}`,
          created: 1,
        })),
      }),
    ];
    const { container } = mount(store);
    expect(screen.queryByText('Question 0')).not.toBeInTheDocument();
    const viewport = container.querySelector<HTMLElement>('#chatScroll')!;
    Object.defineProperties(viewport, {
      clientHeight: { configurable: true, value: 400 },
      scrollHeight: { configurable: true, value: 2000 },
    });
    fireEvent.wheel(viewport, { deltaY: -100 });
    fireEvent.scroll(viewport);
    await screen.findByText('Question 0');
    expect(store.endpoints.transcriptBodies).not.toHaveBeenCalled();
    expect(screen.queryByRole('button', { name: 'Load earlier messages' })).not.toBeInTheDocument();
  });
});

it.each(['shell', 'spawn_agent'])('marks a saved %s without a receipt as unconfirmed', (name) => {
  const store = setup([]);
  const messages = convertServerMessages([
    {
      id: 1,
      role: 'assistant',
      response_id: 'r1',
      parts: [
        { type: 'tool_call', tool_name: 'shell', tool_call_id: 'first' },
        {
          type: 'tool_call',
          tool_name: name,
          tool_call_id: 'pending',
          tool_status: 'unconfirmed',
        },
      ],
    },
  ]);
  store.sessions.value = [testSession({ messages })];
  const { container } = mount(store);
  const group = screen.getByRole('button', { name: /2 tool calls.*Unconfirmed/i });
  fireEvent.click(group);
  expect(container.querySelector('[data-tool-id="first"] .tool-status')?.textContent).toContain(
    'Complete',
  );
  expect(container.querySelector('[data-tool-id="pending"] .tool-status')?.textContent).toContain(
    'Unconfirmed',
  );
});
