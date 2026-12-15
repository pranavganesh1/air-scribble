import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties, FormEvent, ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { ArrowLeft, ArrowRight, BookOpen, Camera, ChevronRight, Hand, LibraryBig, MapPin, PencilLine, Search } from 'lucide-react';
import './style.css';

type Book = {
  id: string; title: string; author: string; category: string; isbn: string;
  shelf: string; available: number; total: number; description: string;
};
type Snapshot = {
  phase: 'welcome' | 'writing' | 'paused' | 'results' | 'details' | 'confirm';
  query: string; generation: number; targets: string[]; captured: number; busy: boolean;
  shortStroke: boolean; cooling: boolean;
  camera: string; preview: string | null; mock: boolean; page: number; resultCount: number;
  suggestions: Book[]; results: Book[]; book: Book | null;
  detailBack: 'results' | 'writing' | 'paused';
  handDetected: boolean;
  pointer: { x: number; y: number; target: string | null; progress: number } | null;
  prediction: { label: string; confidence: number; accepted: boolean } | null;
};

const PreviewImage = memo(function PreviewImage({ preview }: { preview: string | null }) {
  return preview ? <img src={preview} alt="Mirrored webcam preview" /> : <Camera size={38} strokeWidth={1.35} />;
});

function CameraPanel({ state }: { state: Snapshot | null }) {
  return <div className="camera">
    <PreviewImage preview={state?.preview ?? null} />
    <span>{state?.mock ? 'Development mode' : state?.handDetected ? 'Hand detected' : 'Camera preview'}</span>
  </div>;
}

const labels: Record<string, string> = {
  START: 'Start', PAUSE: 'Pause', RESUME: 'Resume', SPACE: 'Space', DELETE: 'Delete',
  CLEAR: 'Clear', SEARCH: 'Search', BACK: 'Back', END: 'End session',
  CONFIRM_END: 'Confirm end session', PREVIOUS: 'Previous', NEXT: 'Next',
};

function useKiosk() {
  const [state, setState] = useState<Snapshot | null>(null);
  const [connection, setConnection] = useState('Connecting to terminal');
  const socket = useRef<WebSocket | null>(null);
  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    function connect() {
      const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
      socket.current = ws;
      ws.onmessage = event => { if (active) setState(JSON.parse(event.data) as Snapshot); };
      ws.onclose = () => {
        if (!active) return;
        setState(null);
        setConnection('Reconnecting to terminal. Keep one kiosk tab open.');
        timer = window.setTimeout(connect, 2000);
      };
    }
    connect();
    return () => {
      active = false;
      clearTimeout(timer);
      socket.current?.close();
    };
  }, []);

  const generation = state?.generation;
  const targetKey = state?.targets.join('|');
  const query = state?.query;
  useLayoutEffect(() => {
    if (generation === undefined) return;
    function publish() {
      const bounds: Record<string, number[]> = {};
      for (const button of document.querySelectorAll<HTMLElement>('[data-target]:not(:disabled)')) {
        const r = button.getBoundingClientRect();
        const clamp = (n: number) => Math.max(0, Math.min(1, n));
        bounds[button.dataset.target!] = [clamp(r.left / innerWidth), clamp(r.top / innerHeight),
          clamp(r.right / innerWidth), clamp(r.bottom / innerHeight)];
      }
      if (socket.current?.readyState === WebSocket.OPEN) {
        socket.current.send(JSON.stringify({ type: 'layout', generation, bounds }));
      }
    }
    const observer = new ResizeObserver(publish);
    observer.observe(document.querySelector('main')!);
    document.querySelectorAll('[data-target]').forEach(el => observer.observe(el));
    window.addEventListener('resize', publish);
    window.addEventListener('scroll', publish, true);
    publish();
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', publish);
      window.removeEventListener('scroll', publish, true);
    };
  }, [generation, targetKey, query]);

  return {
    state, connection,
    devSend(packet: object) {
      if (state?.mock && socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(packet));
    },
  };
}

function App() {
  const { state: s, connection, devSend } = useKiosk();
  const [devText, setDevText] = useState('');
  const pointer = s?.pointer;
  function target(action: string, content: ReactNode = labels[action], kind = '') {
    const active = pointer?.target === action;
    return <button key={action} type="button" className={`target ${kind}${active ? ' targeted' : ''}`}
      data-target={action} disabled={!s?.targets.includes(action)}
      style={{ '--dwell': active ? `${pointer.progress * 100}%` : '0%' } as CSSProperties}
      onClick={() => devSend({ type: 'dev-command', action })}>{content}</button>;
  }
  function mockText(event: FormEvent) {
    event.preventDefault();
    devSend({ type: 'dev-text', text: devText });
    setDevText('');
  }
  const editing = s?.phase === 'writing' || s?.phase === 'paused';
  const ready = s?.camera === 'Camera ready' || s?.mock;
  const book = s?.book;
  const prediction = s?.prediction;
  const queryText = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const element = queryText.current;
    if (element) element.scrollLeft = element.scrollWidth;
  }, [s?.query, editing]);

  return <div className="kiosk">
    <header className="masthead">
      <div className="brand"><LibraryBig size={27} strokeWidth={1.65} /><span>Air Scribble <strong>Library</strong></span></div>
      <div className="system-status" role="status"><i className={ready ? 'ready' : ''} />{s ? s.camera : connection}</div>
    </header>
    <div className="floor">
      <main>
        {(!s || s.phase === 'welcome') && <section className="screen welcome landing">
          <h1>Find your<br />next <em>book.</em></h1>
          <p>Search by title, author, category, ISBN or book ID.</p>
          {target('START', <>Start search <ArrowRight size={22} /></>, 'primary start')}
          <div className="hold-hint"><Hand size={18} aria-hidden="true" /> Open your palm and hold the pointer on Start search.</div>
        </section>}

        {editing && <section className="screen writing">
          <div className="section-top"><h1>Search the catalog</h1>{target('END')}</div>
          <div className="writing-pad">
          <div className="query" aria-live="polite"><Search size={28} /><span ref={queryText} className={s.query ? '' : 'query-hint'}>{s.query || 'Write your first character'}</span></div>
          <p className="feedback" role="status" data-busy={s.busy}>{s.phase === 'paused' ? 'Writing paused' : s.busy ? 'Recognizing character…' :
            pointer ? 'Command mode. Close your palm to return to writing.' :
            s.captured ? 'Writing. Hold still to finish.' :
            s.shortStroke ? 'Stroke too short. Draw one letter over about a second.' :
            prediction?.label === 'ERROR' ? 'Recognition error. Try the stroke again.' :
            prediction?.accepted ? `Added ${prediction.label} · ${s.cooling ? 'wait briefly' : 'ready for the next letter'}` :
            s.cooling ? 'Hold still briefly…' : prediction ? 'No letter recognized. Try a larger, slower stroke.' :
            'Ready to write'}</p>
          </div>
          <div className="actions writing-actions">
            {target(s.phase === 'writing' ? 'PAUSE' : 'RESUME')}
            {target('SPACE')}{target('DELETE')}{target('CLEAR')}
            {target('SEARCH', <><Search size={19} /> Search</>, 'primary search')}
          </div>
          {s.mock && s.phase === 'writing' && <form className="mock-form" onSubmit={mockText}>
            <input aria-label="Development text" value={devText} onChange={event => setDevText(event.target.value)} />
            <button>Add test text</button>
          </form>}
          <div className="suggestions">
            <h2>Suggestions</h2>
            {s.suggestions.length ? <ul>{s.suggestions.map(item => <li key={item.id}>{target(`SUGGEST:${item.id}`, <>
              <BookOpen size={20} /><div><strong>{item.title}</strong><span>{item.author}</span></div><ChevronRight size={18} />
            </>, 'suggestion-row')}</li>)}</ul> :
              <p>{s.query ? 'No matching suggestions yet.' : 'Suggestions appear as you write.'}</p>}
          </div>
        </section>}

        {s?.phase === 'results' && <section className="screen results">
          <div className="section-top"><h1>Search results</h1>{target('END')}</div>
          <p className="result-context">{s.resultCount} {s.resultCount === 1 ? 'match' : 'matches'} for <strong>{s.query.trim()}</strong></p>
          <div className="result-list">
            {s.results.map(item => target(`BOOK:${item.id}`, <>
              <span className="book-icon"><BookOpen size={21} aria-hidden="true" /></span>
              <div className="book-name"><strong>{item.title}</strong><span>{item.author} · {item.category}</span></div>
              <span className={`stock ${item.available ? 'available' : 'unavailable'}`}>{item.available ? `${item.available} available` : 'All copies out'}</span>
              <ChevronRight size={20} />
            </>, 'book-row'))}
            {!s.results.length && <div className="empty-results">
              <Search size={24} aria-hidden="true" />
              <p>Go back and try part of a title or an author’s surname.</p>
            </div>}
          </div>
          <div className="actions pagination">
            {target('BACK', <><ArrowLeft size={18} /> Back</>)}
            {s.targets.includes('PREVIOUS') && target('PREVIOUS')}
            {s.targets.includes('NEXT') && target('NEXT')}
          </div>
        </section>}

        {s?.phase === 'details' && book && <section className="screen details">
          <div className="section-top"><p className="category">{book.category}</p>{target('END')}</div>
          <h1>{book.title}</h1><p className="byline">{book.author}</p>
          <dl className="inventory inventory-summary">
            <div className="shelf-location"><dt><MapPin size={18} aria-hidden="true" /> Shelf location</dt><dd>{book.shelf}</dd></div>
            <div className="copy-count"><dt>Availability</dt><dd>{book.available ? `${book.available} of ${book.total}` : 'All copies out'}</dd>
              {book.available > 0 && <dd className="stock-caption">copies available</dd>}</div>
          </dl>
          <p className="description">{book.description}</p>
          <dl className="inventory inventory-ids">
            <div><dt>ISBN</dt><dd>{book.isbn}</dd></div>
            <div><dt>Book ID</dt><dd>{book.id}</dd></div>
          </dl>
          {target('BACK', <><ArrowLeft size={18} /> {s.detailBack === 'results' ? 'Back to results' : 'Back to search'}</>)}
        </section>}

        {s?.phase === 'confirm' && <section className="screen welcome confirmation">
          <h1>End this session?</h1><p>Your search and results will be cleared.</p>
          <div className="actions">{target('BACK', 'Keep searching')}{target('CONFIRM_END', undefined, 'danger')}</div>
        </section>}
      </main>
      <aside className="guide" aria-label="Gesture guide">
        <h2>Hands-free controls</h2>
        <CameraPanel key={s?.phase} state={s} />
        <div className="gesture"><Hand size={25} /><div><h3>Open palm to select</h3><p>Hold over a control until the ring fills. Lower your palm between selections.</p></div></div>
        <div className="gesture"><PencilLine size={25} /><div><h3>Point to write</h3><p>Draw one character with your index finger, then hold still.</p></div></div>
      </aside>
    </div>
    <footer>Demonstration catalog · Simulated inventory and shelf locations</footer>
    {pointer && pointer.x >= 0 && pointer.x <= 1 && pointer.y >= 0 && pointer.y <= 1 &&
      <div className="pointer" aria-hidden="true" style={{ left: `${pointer.x * 100}%`, top: `${pointer.y * 100}%`,
        '--angle': `${pointer.progress * 360}deg` } as CSSProperties}><span /></div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<App />);
