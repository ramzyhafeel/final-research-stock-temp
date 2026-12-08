// api.js - Centralized API Client for CSE NewsPredict

// Smart origin detection: relative path when served by FastAPI, explicit port 8000 in Vite dev mode
const API_BASE = (typeof window !== 'undefined' && window.location.port === '5173')
  ? 'http://127.0.0.1:8000'
  : (import.meta.env.VITE_API_BASE || '');

export async function fetchOverview() {
  const res = await fetch(`${API_BASE}/api/overview`);
  if (!res.ok) throw new Error(`Overview fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchTopStocks() {
  const res = await fetch(`${API_BASE}/api/stocks`);
  if (!res.ok) throw new Error(`Stocks fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchStockHistory(symbol, range = '1Y') {
  const res = await fetch(`${API_BASE}/api/stocks/${encodeURIComponent(symbol)}/history?range_limit=${range}`);
  if (!res.ok) throw new Error(`History fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchEvents(category = 'ALL', year = null) {
  let url = `${API_BASE}/api/events?category=${encodeURIComponent(category)}`;
  if (year) url += `&year=${year}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Events fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchNews(category = 'ALL', limit = 50) {
  const res = await fetch(`${API_BASE}/api/news?category=${encodeURIComponent(category)}&limit=${limit}`);
  if (!res.ok) throw new Error(`News fetch failed: ${res.statusText}`);
  return res.json();
}

export async function triggerNewsFetch() {
  const res = await fetch(`${API_BASE}/api/news/fetch`, { method: 'POST' });
  if (!res.ok) throw new Error(`News refresh failed: ${res.statusText}`);
  return res.json();
}

export async function predictStockReaction(payload) {
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error(`Prediction failed: ${res.statusText}`);
  return res.json();
}

export async function fetchPredictionsLog() {
  const res = await fetch(`${API_BASE}/api/predictions`);
  if (!res.ok) throw new Error(`Prediction log fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchModelPerformance() {
  const res = await fetch(`${API_BASE}/api/models/performance`);
  if (!res.ok) throw new Error(`Model performance fetch failed: ${res.statusText}`);
  return res.json();
}

export function getDownloadUrl(filename) {
  return `${API_BASE}/api/downloads/${filename}`;
}
