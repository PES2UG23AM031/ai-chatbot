import { FormEvent, useEffect, useMemo, useRef, useState } from 'react';
import { Bot, Database, Mic, Moon, RefreshCw, Search, Send, Sun, Upload, Volume2 } from 'lucide-react';
import { fetchStats, retrainModel, sendChat, sendFeedback, uploadDataset } from './api';
import type { ChatMessage, SpeechRecognitionConstructor, Stats } from './types';

declare global {
  interface Window {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  }
}

const sessionId = crypto.randomUUID();

function speak(text: string) {
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: 'Hello. Ask me about admissions, courses, fees, scholarships, hostels, transport, exams, placements, certificates, or campus rules.',
    },
  ]);
  const [input, setInput] = useState('');
  const [isDark, setIsDark] = useState(false);
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [stats, setStats] = useState<Stats | null>(null);
  const [adminLog, setAdminLog] = useState('');
  const recognitionRef = useRef<ReturnType<SpeechRecognitionConstructor> | null>(null);
  const lastUserMessage = useMemo(() => [...messages].reverse().find((m) => m.role === 'user'), [messages]);
  const lastAssistantMessage = useMemo(() => [...messages].reverse().find((m) => m.role === 'assistant' && m.id !== 'welcome'), [messages]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
  }, [isDark]);

  useEffect(() => {
    fetchStats().then(setStats).catch(() => undefined);
  }, []);

  async function submit(messageOverride?: string) {
    const text = (messageOverride ?? input).trim();
    if (!text || loading) return;
    setInput('');
    setLoading(true);
    const user: ChatMessage = { id: crypto.randomUUID(), role: 'user', text };
    setMessages((current) => [...current, user]);
    try {
      const data = await sendChat(text, sessionId);
      const assistant: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        text: data.response,
        intent: data.intent,
        confidence: data.confidence,
        source: data.source,
        suggestions: data.suggestions,
      };
      setMessages((current) => [...current, assistant]);
      fetchStats().then(setStats).catch(() => undefined);
    } catch {
      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: 'assistant', text: 'The API is not reachable. Start the FastAPI backend and try again.' },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function startVoice() {
    const SpeechRecognition = window.SpeechRecognition ?? window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setAdminLog('Voice recognition is not supported in this browser.');
      return;
    }
    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = 'en-IN';
    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      setInput(transcript);
      void submit(transcript);
    };
    recognition.onend = () => setListening(false);
    recognitionRef.current = recognition;
    setListening(true);
    recognition.start();
  }

  async function rate(rating: number) {
    if (!lastUserMessage || !lastAssistantMessage) return;
    await sendFeedback({
      session_id: sessionId,
      message: lastUserMessage.text,
      response: lastAssistantMessage.text,
      rating,
    });
    setAdminLog(`Feedback saved with rating ${rating}.`);
    setStats(await fetchStats());
  }

  async function handleUpload(file: File | undefined) {
    if (!file) return;
    const result = await uploadDataset(file);
    setAdminLog(`Uploaded ${result.rows} dataset rows.`);
    setStats(await fetchStats());
  }

  async function handleRetrain() {
    setAdminLog('Retraining model...');
    const result = await retrainModel();
    setAdminLog(`Best model: ${result.best_model}, accuracy: ${result.accuracy}, macro F1: ${result.macro_f1}`);
    setStats(await fetchStats());
  }

  return (
    <main className="min-h-screen bg-paper text-ink transition-colors dark:bg-zinc-950 dark:text-zinc-100">
      <div className="mx-auto grid min-h-screen max-w-7xl grid-cols-1 gap-4 p-4 lg:grid-cols-[1fr_360px]">
        <section className="flex min-h-[70vh] flex-col overflow-hidden rounded-lg border border-zinc-200 bg-white shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
          <header className="flex items-center justify-between border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
            <div className="flex items-center gap-3">
              <div className="grid h-10 w-10 place-items-center rounded-lg bg-mint text-white"><Bot size={22} /></div>
              <div>
                <h1 className="text-lg font-semibold">AI Student Query Chatbot</h1>
                <p className="text-sm text-zinc-600 dark:text-zinc-400">NLP intent classification with FAQ fallback</p>
              </div>
            </div>
            <button aria-label="Toggle theme" className="rounded-lg border border-zinc-300 p-2 dark:border-zinc-700" onClick={() => setIsDark((value) => !value)}>
              {isDark ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </header>

          <div className="flex-1 space-y-4 overflow-y-auto p-4">
            {messages.map((message) => (
              <article key={message.id} className={`max-w-[86%] rounded-lg px-4 py-3 ${message.role === 'user' ? 'ml-auto bg-mint text-white' : 'bg-zinc-100 dark:bg-zinc-800'}`}>
                <p className="whitespace-pre-wrap text-sm leading-6">{message.text}</p>
                {message.intent && (
                  <p className="mt-2 text-xs opacity-75">Intent: {message.intent} | Confidence: {message.confidence} | Source: {message.source}</p>
                )}
                {message.suggestions && message.suggestions.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    {message.suggestions.slice(0, 3).map((suggestion) => (
                      <button key={suggestion} className="rounded-md bg-white/80 px-2 py-1 text-left text-xs text-ink dark:bg-zinc-700 dark:text-zinc-100" onClick={() => void submit(suggestion)}>
                        {suggestion}
                      </button>
                    ))}
                  </div>
                )}
              </article>
            ))}
          </div>

          <form className="border-t border-zinc-200 p-4 dark:border-zinc-800" onSubmit={(event: FormEvent) => { event.preventDefault(); void submit(); }}>
            <div className="flex gap-2">
              <input className="min-w-0 flex-1 rounded-lg border border-zinc-300 bg-white px-4 py-3 text-sm dark:border-zinc-700 dark:bg-zinc-950" value={input} onChange={(event) => setInput(event.target.value)} placeholder="Ask a student services question" />
              <button type="button" aria-label="Voice input" className="rounded-lg border border-zinc-300 p-3 dark:border-zinc-700" onClick={startVoice}><Mic size={18} className={listening ? 'text-coral' : ''} /></button>
              <button type="button" aria-label="Read latest answer" className="rounded-lg border border-zinc-300 p-3 dark:border-zinc-700" onClick={() => lastAssistantMessage && speak(lastAssistantMessage.text)}><Volume2 size={18} /></button>
              <button type="submit" aria-label="Send" className="rounded-lg bg-coral px-4 text-white disabled:opacity-50" disabled={loading}><Send size={18} /></button>
            </div>
          </form>
        </section>

        <aside className="space-y-4">
          <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
            <h2 className="mb-3 flex items-center gap-2 font-semibold"><Database size={18} /> Admin Dashboard</h2>
            <div className="grid grid-cols-2 gap-2 text-sm">
              <Stat label="Chats" value={stats?.conversations ?? 0} />
              <Stat label="FAQ Rows" value={stats?.faq_entries ?? 0} />
              <Stat label="Feedback" value={stats?.feedback ?? 0} />
              <Stat label="Avg Rating" value={stats?.average_rating ?? 0} />
            </div>
            <p className="mt-3 text-sm text-zinc-600 dark:text-zinc-400">Model: {stats?.model?.best_model ?? 'pending'} | Accuracy: {stats?.model?.accuracy ?? 'n/a'}</p>
            <div className="mt-4 flex gap-2">
              <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-zinc-300 px-3 py-2 text-sm dark:border-zinc-700">
                <Upload size={16} /> Upload
                <input type="file" accept=".csv,.json" className="hidden" onChange={(event) => void handleUpload(event.target.files?.[0])} />
              </label>
              <button className="flex items-center gap-2 rounded-lg bg-mint px-3 py-2 text-sm text-white" onClick={() => void handleRetrain()}><RefreshCw size={16} /> Retrain</button>
            </div>
            {adminLog && <p className="mt-3 rounded-md bg-zinc-100 p-2 text-sm dark:bg-zinc-800">{adminLog}</p>}
          </section>

          <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
            <h2 className="mb-3 flex items-center gap-2 font-semibold"><Search size={18} /> Feedback</h2>
            <div className="flex gap-2">
              {[1, 2, 3, 4, 5].map((rating) => (
                <button key={rating} className="h-9 w-9 rounded-lg border border-zinc-300 text-sm dark:border-zinc-700" onClick={() => void rate(rating)}>{rating}</button>
              ))}
            </div>
          </section>
        </aside>
      </div>
    </main>
  );
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="rounded-lg bg-zinc-100 p-3 dark:bg-zinc-800">
      <p className="text-xs text-zinc-500 dark:text-zinc-400">{label}</p>
      <p className="text-lg font-semibold">{value}</p>
    </div>
  );
}
