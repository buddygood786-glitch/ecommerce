// Must share a hostname with the page's own origin (not just resolve to the
// same loopback address) — browsers treat "localhost" and "127.0.0.1" as
// different sites, which silently blocks SameSite cookies (the auth session)
// between them even though both reach the same server.
const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:3000';
async function request(path, options = {}) {
  let response;
  try { response = await fetch(`${API_BASE}${path}`, { ...options, credentials: 'include', signal: AbortSignal.timeout(260000) }); }
  catch (error) { throw new Error(error.name === 'TimeoutError' ? 'The request timed out. Refresh history before retrying.' : 'Cannot reach the API. Check that the application is running.'); }
  let data;
  try { data = await response.json(); } catch { throw new Error('The server returned an unreadable response'); }
  if (!response.ok) throw Object.assign(new Error(data.error || 'Request failed'), { data, status: response.status });
  return data;
}
const send = (path, payload, method = 'POST') => request(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
export const getHealth = () => request('/api/health');
export const listGenerations = before => request(`/api/generations?limit=20${before ? `&before=${before}` : ''}`);
export const getCatalog = (category, before) => request(`/api/catalog?limit=24${category ? `&category=${category}` : ''}${before ? `&before=${before}` : ''}`);
export const getGeneration = id => request(`/api/generations/${id}`);
export const generateCopy = payload => send('/api/generations', payload);
export const saveCopy = (id, payload) => send(`/api/generations/${id}`, payload, 'PATCH');
export const extractFacts = payload => send('/api/extractions', payload);
export const summarize = (category, reviews) => send('/api/review-summaries', { category, reviews });
export const startBulkSummary = (category, reviews) => send('/api/review-summaries/bulk', { category, reviews });
export const getBulkSummaryStatus = jobId => request(`/api/review-summaries/bulk/${jobId}`);
export const cancelBulkSummary = jobId => send(`/api/review-summaries/bulk/${jobId}/cancel`, {});
export const predictPreferences = events => send('/api/preferences', { events });
export const recommend = preferencesId => send('/api/recommendations', { preferencesId });
export const getActivity = () => request('/api/activity');
export const getModelPerformance = () => request('/api/model-performance');
export const login = password => send('/api/login', { password });
export const logout = () => send('/api/logout', {});
