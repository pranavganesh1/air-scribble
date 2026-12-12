import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties, FormEvent, ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { ArrowLeft, ArrowRight, BookOpen, Camera, ChevronRight, Hand, LibraryBig, PencilLine, Search } from 'lucide-react';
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
  pointer: { x: number; y: number; target: string | null; progress: number } | null;
  prediction: { label: string; confidence: number; accepted: boolean } | null;
};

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

  return <div className="kiosk">
    <header className="masthead">
      <div className="brand"><LibraryBig size={27} strokeWidth={1.65} /><span>AirLetters <strong>Library</strong></span></div>
      <div className="system-status" role="status"><i className={ready ? 'ready' : ''} />{s ? s.camera : connection}</div>
    </header>
    <div className="floor">
      <main>
        {(!s || s.phase === 'welcome') && <section className="screen welcome">
          <div className="welcome-mark"><BookOpen size={32} strokeWidth={1.45} /></div>
          <h1>Find your next<br />book.</h1>
          <p>Search the library catalog by title, author, category, ISBN or book ID.</p>
          {target('START', <>Start search <ArrowRight size={22} /></>, 'primary start')}
          <div className="hold-hint">Open your palm. Hold the pointer on Start search.</div>
        </section>}

        {editing && <section className="screen writing">
          <div className="section-top"><h1>Search the catalog</h1>{target('END')}</div>
          <div className="query" aria-live="polite"><Search size={28} /><span>{s.query || 'Write your first character'}</span></div>
          <p className="feedback" role="status">{s.phase === 'paused' ? 'Writing paused' : s.busy ? 'Recognizing character…' :
            pointer ? 'Command mode. Close your palm to return to writing.' :
            s.captured ? `Capturing stroke · ${s.captured} frames. Hold still to finish.` :
            s.shortStroke ? 'Stroke too short. Draw one letter over about a second.' :
            prediction?.label === 'ERROR' ? 'Recognition error. Try the stroke again.' :
            prediction?.accepted ? `Added ${prediction.label} · ${s.cooling ? 'wait briefly' : 'ready for the next letter'}` :
            s.cooling ? 'Hold still briefly…' : prediction ? 'No letter recognized. Try a larger, slower stroke.' :
            'Ready to write'}</p>
          <div className="actions">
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
            {s.suggestions.length ? <ul>{s.suggestions.map(item => <li key={item.id}><b>{item.title}</b><span>{item.author}</span></li>)}</ul> :
              <p>{s.query ? 'No matching suggestions yet.' : 'Suggestions appear as you write.'}</p>}
          </div>
        </section>}

        {s?.phase === 'results' && <section className="screen results">
          <div className="section-top"><h1>Search results</h1>{target('END')}</div>
          <p className="result-context">{s.resultCount} {s.resultCount === 1 ? 'match' : 'matches'} for <strong>{s.query.trim()}</strong></p>
          <div className="result-list">
            {s.results.map(item => target(`BOOK:${item.id}`, <>
              <BookOpen size={23} /><div><strong>{item.title}</strong><span>{item.author} · {item.category}</span></div>
              <span className={item.available ? 'available' : 'unavailable'}>{item.available ? `${item.available} available` : 'All copies out'}</span>
              <ChevronRight size={20} />
            </>, 'book-row'))}
            {!s.results.length && <p>Try a shorter part of the title or an author’s surname.</p>}
          </div>
          <div className="actions pagination">
            {target('BACK', <><ArrowLeft size={18} /> Back</>)}
            {s.targets.includes('PREVIOUS') && target('PREVIOUS')}
            {s.targets.includes('NEXT') && target('NEXT')}
          </div>
        </section>}

        {s?.phase === 'details' && book && <section className="screen details">
          <div className="section-top"><p className="category">{book.category}</p>{target('END')}</div>
          <h1>{book.title}</h1><p className="byline">{book.author}</p><p className="description">{book.description}</p>
          <dl className="inventory">
            <div><dt>Availability</dt><dd>{book.available} of {book.total} copies</dd></div>
            <div><dt>Shelf</dt><dd>{book.shelf}</dd></div>
            <div><dt>ISBN</dt><dd>{book.isbn}</dd></div>
            <div><dt>Book ID</dt><dd>{book.id}</dd></div>
          </dl>
          {target('BACK', <><ArrowLeft size={18} /> Back to results</>)}
        </section>}

        {s?.phase === 'confirm' && <section className="screen welcome">
          <h1>End this session?</h1><p>Your search and results will be cleared.</p>
          <div className="actions">{target('BACK')}{target('CONFIRM_END', undefined, 'danger')}</div>
        </section>}
      </main>
      <aside className="guide" aria-label="Gesture guide">
        <h2>Hands-free controls</h2>
        <div className="camera">
          {s?.preview ? <img src={s.preview} alt="Mirrored webcam preview" /> : <Camera size={38} strokeWidth={1.35} />}
          <span>{s?.mock ? 'Development mode' : 'Camera preview'}</span>
        </div>
        <div className="gesture"><Hand size={28} /><div><h3>Open palm to select</h3><p>Move onto a control and hold. Lower your palm between selections.</p></div></div>
        <div className="gesture"><PencilLine size={28} /><div><h3>Point to write</h3><p>Extend only your index finger. Draw one character, then hold still.</p></div></div>
      </aside>
    </div>
    <footer><span>Contactless catalog terminal</span><span>Demonstration catalog · Simulated inventory and shelf locations</span></footer>
    {pointer && pointer.x >= 0 && pointer.x <= 1 && pointer.y >= 0 && pointer.y <= 1 &&
      <div className="pointer" aria-hidden="true" style={{ left: `${pointer.x * 100}%`, top: `${pointer.y * 100}%`,
        '--angle': `${pointer.progress * 360}deg` } as CSSProperties}><span /></div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<App />);
