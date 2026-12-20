import type { Stats } from './types';

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api';

export async function sendChat(message: string, sessionId: string) {
  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId }),
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function sendFeedback(payload: {
  session_id: string;
  message: string;
  response: string;
  rating: number;
  comment?: string;
}) {
  const response = await fetch(`${API_BASE}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function fetchStats(): Promise<Stats> {
  const response = await fetch(`${API_BASE}/stats`);
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function retrainModel() {
  const response = await fetch(`${API_BASE}/train`, { method: 'POST' });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function uploadDataset(file: File) {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch(`${API_BASE}/upload_dataset`, { method: 'POST', body: form });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
