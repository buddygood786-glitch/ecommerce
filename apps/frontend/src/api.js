const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:3000';
async function request(path, options = {}) {
  let response;
  try { response = await fetch(`${API_BASE}${path}`, { ...options, signal: AbortSignal.timeout(260000) }); }
  catch (error) { throw new Error(error.name === 'TimeoutError' ? 'The request timed out. Refresh history before retrying.' : 'Cannot reach the API. Check that the application is running.'); }
  let data;
  try { data = await response.json(); } catch { throw new Error('The server returned an unreadable response'); }
  if (!response.ok) throw Object.assign(new Error(data.error || 'Request failed'), { data });
  return data;
}
const send = (path, payload, method = 'POST') => request(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
export const getHealth = () => request('/api/health');
export const listGenerations = before => request(`/api/generations?limit=20${before ? `&before=${before}` : ''}`);
export const getGeneration = id => request(`/api/generations/${id}`);
export const generateCopy = payload => send('/api/generations', payload);
export const saveCopy = (id, payload) => send(`/api/generations/${id}`, payload, 'PATCH');
export const extractFacts = payload => send('/api/extractions', payload);
export const summarize = reviews => send('/api/review-summaries', { reviews });
export const predictPreferences = events => send('/api/preferences', { events });
export const recommend = preferencesId => send('/api/recommendations', { preferencesId });
export const getActivity = () => request('/api/activity');
