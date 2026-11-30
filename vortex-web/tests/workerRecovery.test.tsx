// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

import { afterEach, describe, expect, test } from 'bun:test';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import App from '../src/App';
import { ThemeContext, type ThemeContextValue } from '../src/contexts/ThemeContextCore';
import type { OpenFileResult, WorkerLike } from '../src/workers/VortexWorker';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const themeValue: ThemeContextValue = {
  choice: 'system',
  resolved: 'light',
  setChoice() {},
};

const sampleOpenResult: OpenFileResult = {
  rowCount: 100,
  dtype: 'i64',
  layoutTree: {
    id: 'root',
    encoding: 'vortex.struct',
    dtype: '{a=i64}',
    rowCount: 100,
    rowOffset: 0,
    metadataBytes: 64,
    segmentIds: [],
    childType: { kind: 'root' },
    children: [],
  },
  segments: [
    {
      index: 0,
      byteOffset: 0,
      byteLength: 256,
      alignment: 64,
      column: null,
      layoutPath: 'root',
    },
  ],
  fileStructure: {
    fileSize: 512,
    version: 1,
    postscriptSize: 64,
    totalDataBytes: 256,
    totalMetadataBytes: 128,
  },
};

interface PostedMessage {
  type: string;
  id?: number;
  file?: File;
}

class StubWorker implements WorkerLike {
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: ErrorEvent) => void) | null = null;
  posted: PostedMessage[] = [];
  postedAfterTerminate: PostedMessage[] = [];
  terminated = false;

  private readonly onPost: (worker: StubWorker, msg: PostedMessage) => void;

  constructor(onPost: (worker: StubWorker, msg: PostedMessage) => void) {
    this.onPost = onPost;
  }

  postMessage(message: unknown): void {
    const msg = message as PostedMessage;
    if (this.terminated) {
      this.postedAfterTerminate.push(msg);
      return;
    }
    this.posted.push(msg);
    this.onPost(this, msg);
  }

  terminate(): void {
    this.terminated = true;
  }

  emitResult(id: number, data: unknown): void {
    this.onmessage?.({ data: { type: 'result', id, data } } as MessageEvent);
  }

  emitRequestError(id: number, error: string): void {
    this.onmessage?.({ data: { type: 'error', id, error } } as MessageEvent);
  }

  emitFatalError(message: string): void {
    this.onerror?.({ message } as ErrorEvent);
  }
}

const originalWorker = globalThis.Worker;
const originalFetch = globalThis.fetch;
let mountedRoot: Root | null = null;
let mountedContainer: HTMLDivElement | null = null;

afterEach(async () => {
  globalThis.fetch = originalFetch;
  if (mountedRoot) {
    const root = mountedRoot;
    mountedRoot = null;
    await act(async () => {
      root.unmount();
    });
  }
  mountedContainer?.remove();
  mountedContainer = null;
  globalThis.Worker = originalWorker;
});

function installStubWorkers(
  onPost: (worker: StubWorker, msg: PostedMessage, idx: number) => void = () => {},
): StubWorker[] {
  const workers: StubWorker[] = [];
  const FakeWorkerCtor = class {
    constructor() {
      const idx = workers.length;
      const stub = new StubWorker((w, msg) => onPost(w, msg, idx));
      workers.push(stub);
      // biome-ignore lint/correctness/noConstructorReturn: stub constructor delegates to StubWorker instance.
      return stub;
    }
  };
  globalThis.Worker = FakeWorkerCtor as unknown as typeof Worker;
  return workers;
}

async function mountApp(): Promise<HTMLDivElement> {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  mountedRoot = root;
  mountedContainer = container;
  await act(async () => {
    root.render(
      <ThemeContext.Provider value={themeValue}>
        <App />
      </ThemeContext.Provider>,
    );
  });
  return container;
}

async function chooseFile(container: HTMLElement, name: string): Promise<void> {
  const input = container.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(input, 'files', {
    configurable: true,
    value: [new File(['sample'], name)],
  });
  await act(async () => {
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

describe('App worker recovery', () => {
  test('recreates worker after fatal crash and keeps live worker reusable after ordinary errors', async () => {
    const workers = installStubWorkers((w, msg, idx) => {
      if (msg.type !== 'open' || !msg.file || msg.id === undefined) return;
      if (idx === 0) {
        queueMicrotask(() => w.emitFatalError('WASM unreachable'));
      } else if (msg.file.name === 'bad.vortex') {
        queueMicrotask(() => w.emitRequestError(msg.id!, 'Invalid Vortex magic bytes'));
      } else {
        queueMicrotask(() => w.emitResult(msg.id!, sampleOpenResult));
      }
    });

    const container = await mountApp();
    expect(workers).toHaveLength(1);

    await chooseFile(container, 'crash.vortex');
    expect(workers[0]!.terminated).toBe(true);
    expect(workers[0]!.postedAfterTerminate).toEqual([]);
    expect(container.querySelector('[role="alert"]')?.textContent).toContain(
      'Worker error: WASM unreachable',
    );

    await chooseFile(container, 'bad.vortex');
    expect(workers).toHaveLength(2);
    expect(workers[1]!.terminated).toBe(false);
    expect(workers[1]!.posted.some((m) => m.type === 'close')).toBe(true);
    expect(container.querySelector('[role="alert"]')?.textContent).toContain(
      'Invalid Vortex magic bytes',
    );

    await chooseFile(container, 'good.vortex');
    expect(workers).toHaveLength(2);
    expect(container.querySelector('[role="alert"]')).toBeNull();
    expect(container.textContent).toContain('good.vortex');
  });

  test('aborts in-flight URL fetch on unmount without creating a new worker when it settles', async () => {
    const workers = installStubWorkers();
    let resolveBlob!: (blob: Blob) => void;
    const blobPromise = new Promise<Blob>((resolve) => {
      resolveBlob = resolve;
    });
    let fetchSignal: AbortSignal | undefined;
    globalThis.fetch = ((_input: unknown, init?: RequestInit) => {
      fetchSignal = init?.signal ?? undefined;
      return Promise.resolve({ ok: true, blob: () => blobPromise } as Response);
    }) as typeof fetch;

    const container = await mountApp();
    expect(workers).toHaveLength(1);

    const urlInput = container.querySelector<HTMLInputElement>('input[type="url"]')!;
    const form = container.querySelector<HTMLFormElement>('form')!;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
    await act(async () => {
      setter?.call(urlInput, 'https://example.test/late.vortex');
      urlInput.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await act(async () => {
      form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    });

    const root = mountedRoot!;
    mountedRoot = null;
    await act(async () => {
      root.unmount();
    });

    expect(fetchSignal?.aborted).toBe(true);
    expect(workers[0]!.terminated).toBe(true);

    await act(async () => {
      resolveBlob(new Blob(['late']));
    });

    expect(workers).toHaveLength(1);
  });
});
