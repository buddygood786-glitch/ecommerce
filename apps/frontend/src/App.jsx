import { useEffect, useState } from 'react';
import { generateCopy, getHealth, listGenerations, getGeneration, saveCopy, extractFacts, summarize, startBulkSummary, getBulkSummaryStatus, cancelBulkSummary, predictPreferences, recommend, getActivity, getModelPerformance, getCatalog, login, logout } from './api.js';
import Shop from './Shop.jsx';

const empty = { category: 'shirt', subcategory: '', audience: 'unisex', color: '', material: '', fit: '', pattern: '', closure: '', use_case: '', sleeve: '', collar: '', rise: '', length: '', waistband: '', pockets: '', upper_material: '', sole_material: '', toe_shape: '', heel_type: '', features: '' };
const example = { ...empty, subcategory: 'formal shirt', audience: 'men', color: 'navy blue', material: 'cotton', fit: 'regular', pattern: 'solid', closure: 'button', use_case: 'office', sleeve: 'long sleeve', collar: 'spread collar' };
const categoryFields = { shirt: ['sleeve','collar'], pants: ['rise','length','waistband','pockets'], shoe: ['upper_material','sole_material','toe_shape','heel_type'] };
const commonFields = ['color','material','fit','pattern','closure','use_case'];
const label = value => value.replaceAll('_', ' ').replace(/^./, char => char.toUpperCase());
const categoryLabels = { shirt: 'Shirts', pants: 'Pants', shoe: 'Shoes' };
const photoModes = ['photo', 'photo_recommendation'];
function productFrom(form, inputMode = 'guided', specification = null) {
  const attributes = {};
  for (const key of [...commonFields,...categoryFields[form.category], 'features']) {
    attributes[key] = ['features','pockets'].includes(key) ? form[key].split(',').map(value => value.trim()).filter(Boolean) : form[key].trim() || null;
  }
  return { category: form.category, subcategory: form.subcategory, audience: form.audience, attributes, inputMode, specification: specification || null };
}
export default function App() {
  const [tab, setTab] = useState('studio');
  const [form, setForm] = useState(empty);
  const [mode, setMode] = useState('guided');
  const [specification, setSpecification] = useState('');
  const [image, setImage] = useState(null);
  const [confirmed, setConfirmed] = useState(false);
  const [health, setHealth] = useState({ api: 'checking', mongodb: 'checking', model: 'checking' });
  const [history, setHistory] = useState([]);
  const [hasMore, setHasMore] = useState(false);
  const [result, setResult] = useState(null);
  const [draft, setDraft] = useState({ title: '', description: '' });
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [reviews, setReviews] = useState('');
  const [reviewCategory, setReviewCategory] = useState('shirt');
  const [bulkReviews, setBulkReviews] = useState('');
  const [bulkJob, setBulkJob] = useState(null);
  const [bulkError, setBulkError] = useState('');
  const [reviewResult, setReviewResult] = useState(null);
  const [activity, setActivity] = useState([]);
  const [performance, setPerformance] = useState(null);
  const [catalog, setCatalog] = useState(null);
  const [events, setEvents] = useState([]);
  const [action, setAction] = useState('like');
  const [profile, setProfile] = useState(null);
  const [recommendations, setRecommendations] = useState(null);
  const [authed, setAuthed] = useState(null);
  const [loginPassword, setLoginPassword] = useState('');
  const [loginError, setLoginError] = useState('');
  const [loginBusy, setLoginBusy] = useState(false);

  async function refresh() {
    const [healthResult, historyResult] = await Promise.allSettled([getHealth(), listGenerations()]);
    if (healthResult.status === 'fulfilled') setHealth(healthResult.value);
    else setHealth({ api: 'offline', mongodb: 'unknown', model: 'unknown' });
    if (historyResult.status === 'fulfilled') { setHistory(historyResult.value); setHasMore(historyResult.value.length === 20); }
    else setError(historyResult.reason.message);
  }
  useEffect(() => {
    getHealth().then(result => {
      setAuthed(true);
      setHealth(result);
      listGenerations().then(items => { setHistory(items); setHasMore(items.length === 20); }).catch(failure => setError(failure.message));
      getActivity().then(records => {
        setReviewResult(records.find(item => item.task === 'review_summarization') || null);
        setProfile(records.find(item => item.task === 'preference_prediction') || null);
        setActivity(records.filter(item => item.task === 'review_summarization'));
      }).catch(() => {});
    }).catch(failure => {
      if (failure.status === 401) { setAuthed(false); return; }
      setAuthed(true);
      setHealth({ api: 'offline', mongodb: 'unknown', model: 'unknown' });
    });
  }, []);
  async function handleLogin(event) {
    event.preventDefault();
    setLoginBusy(true); setLoginError('');
    try { await login(loginPassword); setLoginPassword(''); setAuthed(true); await refresh(); }
    catch (failure) { setLoginError(failure.message); }
    finally { setLoginBusy(false); }
  }
  function handleLogout() { logout().catch(() => {}).finally(() => setAuthed(false)); }
  // Loaded once, on first visit to the tab -- these are static training
  // records on disk, not live data, so there is nothing to keep polling.
  useEffect(() => {
    if (tab === 'performance' && !performance) getModelPerformance().then(setPerformance).catch(failure => setError(failure.message));
  }, [tab]);
  // Loaded once per tab visit, not kept polling -- the underlying data only
  // changes when a product studio approval happens, and that flow already
  // has its own feedback (the notice banner). One section per category,
  // capped at 15 each, fetched in parallel rather than one combined list.
  useEffect(() => {
    if (tab !== 'catalog' || catalog) return;
    Promise.all(['shirt','pants','shoe'].map(category => getCatalog(category, 15)))
      .then(([shirt, pants, shoe]) => setCatalog({ shirt, pants, shoe }))
      .catch(failure => setError(failure.message));
  }, [tab, catalog]);
  function refreshActivity() { getActivity().then(records => setActivity(records.filter(item => item.task === 'review_summarization'))).catch(() => {}); }
  // Bulk summarization polls in its own effect rather than using the global
  // busy/run() wrapper — it runs for minutes in the background on the
  // server, and the rest of the app should stay usable while it does.
  useEffect(() => {
    if (!bulkJob || bulkJob.status !== 'running') return;
    const timer = setInterval(async () => {
      // The status response has no jobId field of its own (it's only ever
      // known as the URL param) -- merge, don't replace, or jobId goes
      // undefined after the first poll and every poll after 404s forever.
      try {
        const status = await getBulkSummaryStatus(bulkJob.jobId);
        setBulkJob(current => ({ ...current, ...status }));
        if (status.status === 'done') refreshActivity();
      }
      catch (failure) { setBulkError(failure.message); }
    }, 2000);
    return () => clearInterval(timer);
  }, [bulkJob?.jobId, bulkJob?.status]);
  async function startBulk() {
    setBulkError('');
    const lines = bulkReviews.split('\n').map(value => value.trim()).filter(Boolean);
    if (!lines.length) return;
    try { const { jobId, totalBatches } = await startBulkSummary(reviewCategory, lines); setBulkJob({ jobId, totalBatches, status: 'running', completedBatches: 0, currentLevel: 0, startedAt: Date.now() }); }
    catch (failure) { setBulkError(failure.message); }
  }
  async function cancelBulk() {
    if (!bulkJob?.jobId) return;
    try { const status = await cancelBulkSummary(bulkJob.jobId); setBulkJob(current => ({ ...current, ...status })); }
    catch (failure) { setBulkError(failure.message); }
  }
  function bulkEta(job) {
    if (!job?.startedAt || !job.completedBatches || !job.totalBatches) return null;
    const elapsedMs = Date.now() - job.startedAt;
    const fraction = job.completedBatches / job.totalBatches;
    const remainingMin = Math.ceil((elapsedMs / fraction - elapsedMs) / 60000);
    return remainingMin <= 1 ? 'less than a minute left' : `~${remainingMin} min left`;
  }
  async function run(name, fn) {
    setBusy(name); setError(''); setNotice('');
    try { await fn(); } catch (failure) { setError(failure.message); }
    finally { setBusy(''); }
  }
  function selectResult(record) { setResult(record); setDraft(record.draft || record.output || { title: '', description: '' }); }
  function update(event) { setForm(current => ({ ...current, [event.target.name]: event.target.value })); }
  async function upload(event) {
    const file = event.target.files?.[0];
    setImage(null); setConfirmed(false);
    if (!file) return;
    if (!['image/jpeg','image/png','image/webp'].includes(file.type) || file.size > 5 * 1024 * 1024) { setError('Choose a JPEG, PNG, or WebP image smaller than 5 MB.'); event.target.value = ''; return; }
    try {
      const data = await new Promise((resolve,reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = reject; reader.readAsDataURL(file); });
      setImage(data); setError('');
    } catch { setError('Could not read the selected image.'); }
  }
  async function extract() {
    await run('Extracting facts', async () => {
      const response = await extractFacts({ category: form.category, specification, image: mode === 'image' ? image : undefined });
      const candidate = response.candidate;
      const next = { ...empty, category: form.category, subcategory: candidate.subcategory, audience: form.audience };
      for (const [key,value] of Object.entries(candidate.attributes)) if (Object.hasOwn(next,key)) next[key] = Array.isArray(value) ? value.join(', ') : value || '';
      setForm(next); setConfirmed(false);
      setNotice('Candidate facts extracted. Check every field, correct mistakes, and confirm below. Materials inferred from an image should remain blank.');
    });
  }
  async function submit(event) {
    event.preventDefault();
    await run('Generating copy', async () => {
      if (photoModes.includes(mode) && !image) throw new Error('Select a product photo first.');
      if (mode !== 'guided' && !photoModes.includes(mode) && !confirmed) throw new Error('Confirm the extracted facts before generating.');
      const payload = photoModes.includes(mode)
        ? { category: form.category, subcategory: form.subcategory || null, audience: form.audience, attributes: {}, inputMode: mode, specification: null, image }
        : productFrom(form, mode, specification);
      try {
        selectResult(await generateCopy(payload));
        setNotice(photoModes.includes(mode) ? 'Draft generated directly from the photo. It has not been fact-checked — review it carefully against the actual product before approving.' : 'Draft saved. Review the title and description before approval.');
      } catch (failure) { if (failure.data?.id) selectResult(failure.data); throw failure; }
      finally { await refresh(); }
    });
  }
  async function review(reviewAction) {
    await run(reviewAction === 'approve' ? 'Approving copy' : 'Saving draft', async () => {
      const updated = await saveCopy(result.id, { output: draft, action: reviewAction, revision: result.revision });
      selectResult(updated); await refresh(); setNotice(reviewAction === 'approve' ? 'Copy approved and added to your recommendation catalog.' : 'Draft saved. Approval is required before catalog use.');
    });
  }
  const ready = !busy && health.ready;
  const changed = result && JSON.stringify(draft) !== JSON.stringify(result.draft);
  const reviewLines = reviews.split('\n').map(value => value.trim()).filter(Boolean);
  if (authed === null) return null;
  if (authed === false) return <main className="login-screen">
    <form className="panel form-panel login-panel" onSubmit={handleLogin}>
      <Heading step="" title="Sign in"/>
      <Field label="Password"><input type="password" autoFocus value={loginPassword} onChange={event => setLoginPassword(event.target.value)} required/></Field>
      {loginError && <div className="error-card" role="alert">{loginError}</div>}
      <div className="actions"><button className="primary" disabled={loginBusy || !loginPassword}>Sign in</button></div>
    </form>
  </main>;
  return <main>
    <header className="topbar"><div><span className="eyebrow">LOCAL PRODUCT CONTENT WORKSPACE</span><h1>Promoter<span>X</span> Product Studio</h1><p>Create factual copy, review customer feedback, and explain product matches.</p></div><div className="health"><Status name="API" value={health.api}/><Status name="MongoDB" value={health.mongodb}/><Status name="Model" value={health.model}/><Status name="Reviews" value={health.reviewModel}/></div></header>
    <div className="toolbar"><nav aria-label="Workspace"><button className={tab === 'studio' ? 'active' : ''} onClick={() => setTab('studio')}>Product studio</button><button className={tab === 'reviews' ? 'active' : ''} onClick={() => setTab('reviews')}>Review highlights</button><button className={tab === 'preferences' ? 'active' : ''} onClick={() => setTab('preferences')}>Preferences & matches</button><button className={tab === 'catalog' ? 'active' : ''} onClick={() => setTab('catalog')}>Product catalog</button><button className={tab === 'performance' ? 'active' : ''} onClick={() => setTab('performance')}>Model performance</button><button className={tab === 'shop' ? 'active' : ''} onClick={() => setTab('shop')}>Shop (customer view)</button></nav><span className="runtime-label">{health.modelInfo?.name || 'Model not connected'} · {health.modelInfo?.stage || 'unknown'}</span><button className="text-button" onClick={handleLogout}>Sign out</button></div>
    {error && <div className="error-card global-message" role="alert">{error}</div>}
    {notice && <div className="notice global-message" role="status">{notice}</div>}
    {busy && <div className="notice global-message" role="status">{busy}…</div>}
    {tab === 'studio' && <>
      <section className="workspace">
        <form className="panel form-panel" onSubmit={submit}>
          <Heading step="01" title="Product facts"/>
          <fieldset disabled={Boolean(busy)}>
          <Field label="Input method"><select value={mode} onChange={event => { setMode(event.target.value); setConfirmed(false); setImage(null); }}><option value="guided">Enter verified facts</option><option value="description">Extract from a specification</option><option value="image">Extract from an image</option><option value="photo">Generate directly from a photo (unverified)</option><option value="photo_recommendation">Generate copy and intended audience from a photo</option></select></Field>
          <div className="grid three spaced"><Field label="Category" required><select name="category" value={form.category} onChange={event => { setForm({ ...empty, category: event.target.value }); setConfirmed(false); }}><option value="shirt">Shirt</option><option value="pants">Pants</option><option value="shoe">Shoe</option></select></Field><Field label="Subcategory" required={!photoModes.includes(mode)}><input required={!photoModes.includes(mode)} maxLength={120} name="subcategory" value={form.subcategory} onChange={update} placeholder="e.g. formal shirt"/></Field><Field label="Audience" required><select name="audience" value={form.audience} onChange={update}><option value="unisex">Unisex</option><option value="men">Men</option><option value="women">Women</option></select></Field></div>
          {mode !== 'guided' && !photoModes.includes(mode) && <div className="extraction-box"><Field label="Product specification"><textarea value={specification} maxLength={1200} onChange={event => { setSpecification(event.target.value); setConfirmed(false); }} placeholder="Paste only known product details" rows={3}/></Field>{mode === 'image' && <><Field label="Product image"><input type="file" accept="image/jpeg,image/png,image/webp" onChange={upload}/></Field>{image && <img className="product-preview" src={image} alt="Selected product for extraction"/>}</>}<button type="button" className="secondary" disabled={!ready || (!specification.trim() && !image)} onClick={extract}>Extract candidate facts</button><p className="hint">Extraction fills the fields below. Review them before generating copy.</p></div>}
          {photoModes.includes(mode) && <div className="extraction-box"><Field label="Product photo"><input type="file" accept="image/jpeg,image/png,image/webp" onChange={upload}/></Field>{image && <img className="product-preview" src={image} alt="Selected product"/>}<p className="warning">{mode === 'photo_recommendation' ? 'The audience suggestion is based on the selected audience and visible style cues. Review the image-generated copy before approval.' : 'The title and description are written directly from this photo, without checking them against any confirmed facts. Review the result carefully against the actual product before approving.'}</p></div>}
          {!photoModes.includes(mode) && <div className="grid two">{[...commonFields,...categoryFields[form.category]].map(name => <Field key={name} label={label(name)} required={name === 'color'}><input name={name} value={form[name]} onChange={update} required={name === 'color'} maxLength={name === 'pockets' ? 1000 : 120} placeholder={['features','pockets'].includes(name) ? 'Comma-separated values' : 'Leave blank if unknown'}/></Field>)}</div>}
          {!photoModes.includes(mode) && <Field label="Additional verified features"><input name="features" value={form.features} onChange={update} maxLength={1000} placeholder="Comma-separated facts"/></Field>}
          {mode !== 'guided' && !photoModes.includes(mode) && <label className="check"><input type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)}/>I have checked and corrected all product facts above.</label>}
          <div className="actions"><button className="primary" disabled={!ready || (mode !== 'guided' && !photoModes.includes(mode) && !confirmed) || (photoModes.includes(mode) && !image)}>Generate product copy</button><button type="button" className="secondary" onClick={() => { setForm(example); setMode('guided'); setNotice('Example facts loaded. Replace them with your actual product details.'); }}>Load example</button><button type="button" className="secondary" onClick={() => { setForm(empty); setResult(null); setImage(null); setSpecification(''); setConfirmed(false); setMode('guided'); setError(''); setNotice(''); }}>Clear</button></div>
          </fieldset>
        </form>
        <section className="panel output-panel"><Heading step="02" title="Review & approve"/>
          {!result && <div className="empty"><div className="spark">+</div><h3>Your draft will appear here</h3><p>Generate copy from confirmed facts, edit it, then approve it for your catalog.</p></div>}
          {result?.status !== 'success' && result && <div className="error-card"><strong>Generation needs attention</strong><p>{result.error}</p>{result.rawOutput && <details><summary>View rejected output</summary><pre>{result.rawOutput}</pre></details>}</div>}
          {result?.status === 'success' && <div className="result-card"><span className="result-label">{changed ? 'UNSAVED EDITS' : result.reviewStatus.toUpperCase()}</span>{photoModes.includes(result.inputMode) ? <p className="warning">Generated directly from a photo — not checked against any confirmed facts. Review carefully against the actual product before approving.</p> : <p className="hint">Facts for this draft: {result.category} · {result.subcategory} · {result.audience} · {Object.values(result.attributes).flat().filter(Boolean).join(', ')}</p>}<Field label="Title"><textarea aria-label="Draft title" rows={2} maxLength={180} value={draft.title} onChange={event => setDraft({ ...draft, title: event.target.value })}/></Field><Field label="Description"><textarea aria-label="Draft description" maxLength={1200} rows={5} value={draft.description} onChange={event => setDraft({ ...draft, description: event.target.value })}/></Field>{result.inputMode === 'photo_recommendation' && <Field label="Recommended for"><textarea aria-label="Recommended for" rows={3} maxLength={500} value={draft.recommendedFor || ''} onChange={event => setDraft({ ...draft, recommendedFor: event.target.value })}/></Field>}{!photoModes.includes(result.inputMode) && <div className="grounding-preview"><span className="grounding-label">Highlighted words trace to a supplied fact</span><p><GroundedText text={draft.title} facts={factWords(result)}/></p><p><GroundedText text={draft.description} facts={factWords(result)}/></p></div>}<div className="actions"><button className="secondary" disabled={Boolean(busy)} onClick={() => review('save')}>Save draft</button><button className="primary" disabled={Boolean(busy) || (result.reviewStatus === 'approved' && !changed)} onClick={() => review('approve')}>Approve copy</button></div><div className="meta"><span>{result.latencyMs} ms</span><span>{result.model?.stage} model · revision {result.revision}</span></div>{result.reviewStatus === 'approved' && !changed && <button className="text-button spaced" onClick={() => { const blob = new Blob([JSON.stringify(result.approvedOutput, null, 2)], { type: 'application/json' }); const url = URL.createObjectURL(blob); const anchor = document.createElement('a'); anchor.href = url; anchor.download = `product-${result.id}.json`; anchor.click(); URL.revokeObjectURL(url); }}>Download approved copy</button>}</div>}
          <p className="warning">Checks reject unsupported wording. Review meaning and product accuracy before approval. Approval saves locally; it does not publish externally.</p>
        </section>
      </section>
      <section className="panel history-panel"><div className="section-heading"><Heading step="03" title="Generation history"/><button className="text-button" disabled={Boolean(busy)} onClick={() => run('Refreshing', refresh)}>Refresh</button></div><div className="table-wrap"><table><thead><tr><th>Created</th><th>Product</th><th>Title</th><th>Status</th><th>Review</th></tr></thead><tbody>{history.length === 0 ? <tr><td colSpan={5} className="no-data">No generations yet.</td></tr> : history.map(item => <tr key={item.id}><td>{new Date(item.createdAt).toLocaleString()}</td><td>{item.subcategory}</td><td>{item.draft?.title || item.output?.title || '—'}</td><td><span className={`status-pill ${item.status}`}>{item.status === 'success' ? item.reviewStatus || 'draft' : item.status}</span></td><td><button className="text-button" disabled={Boolean(busy)} onClick={() => run('Opening draft', async () => selectResult(await getGeneration(item.id)))}>Open</button></td></tr>)}</tbody></table></div>{hasMore && <button className="text-button spaced" disabled={Boolean(busy)} onClick={() => run('Loading history', async () => { const older = await listGenerations(history.at(-1).id); setHistory([...history,...older]); setHasMore(older.length === 20); })}>Load older generations</button>}</section>
    </>}
    {tab === 'reviews' && <section className="workspace"><div className="panel form-panel"><Heading step="01" title="Customer reviews"/><p className="hint">Enter 1–6 lines. It writes one grounded summary sentence from what you give it. Tip: a few longer lines, each covering several points, summarize noticeably better than many short one-point lines — the line count matters more than the total detail.</p><Field label="Product category"><select value={reviewCategory} onChange={event => setReviewCategory(event.target.value)}><option value="shirt">Shirt</option><option value="pants">Pants</option><option value="shoe">Shoe</option></select></Field><Field label="Reviews"><textarea value={reviews} onChange={event => setReviews(event.target.value)} rows={6} placeholder="The shirt fits well, but the sleeves are long.&#10;The color matches the listing."/></Field>{reviewLines.length > 6 && <p className="error-card" role="alert">{reviewLines.length} lines entered — only the first 6 will be used. Remove some for a cleaner summary.</p>}<div className="actions"><button className="primary" disabled={Boolean(busy) || health.reviewModel !== 'ok' || !reviewLines.length} onClick={() => run('Summarizing reviews', async () => { setReviewResult(await summarize(reviewCategory, reviewLines.slice(0, 6))); setNotice('Review summary saved.'); refreshActivity(); })}>Summarize reviews</button></div></div><div className="panel form-panel"><Heading step="02" title="Generated summary"/>{reviewResult ? <><p className="hint">AI-generated from the reviews below · not a direct quote</p><blockquote><p>{reviewResult.summary}</p></blockquote><CopyButton text={reviewResult.summary}/><details><summary>All source reviews</summary><ol>{reviewResult.reviews.map((text,index) => <li key={index}>{text}</li>)}</ol></details></> : <p className="hint">The generated summary will appear here.</p>}</div></section>}
    {tab === 'reviews' && <section className="workspace"><div className="panel form-panel"><Heading step="03" title="Bulk summarize (more than 6 reviews)"/><p className="hint">Paste up to 500 reviews, one per line. Batched into groups of 6, summarized, then merged once more in smaller groups of 3 — capped at that, on purpose: merging further compounds information loss, so a large set comes back as a short multi-sentence summary rather than one unreliable sentence. Runs in the background — minutes, not seconds, for a large set.</p><Field label="Reviews"><textarea value={bulkReviews} onChange={event => setBulkReviews(event.target.value)} rows={10} placeholder="Paste a large number of reviews here, one per line."/></Field>{bulkError && <p className="error-card" role="alert">{bulkError}</p>}<div className="actions"><button className="primary" disabled={health.reviewModel !== 'ok' || bulkJob?.status === 'running' || !bulkReviews.trim()} onClick={startBulk}>Start bulk summary</button></div></div><div className="panel form-panel"><Heading step="04" title="Bulk summary progress"/>{!bulkJob && <p className="hint">Progress and the final summary will appear here.</p>}{bulkJob?.status === 'running' && <><p className="hint">Processing level {bulkJob.currentLevel} · {bulkJob.completedBatches} / {bulkJob.totalBatches} batches{bulkEta(bulkJob) && ` · ${bulkEta(bulkJob)}`}</p><div className="progress-track"><div className="progress-fill" style={{ width: `${Math.min(100, (bulkJob.completedBatches / Math.max(bulkJob.totalBatches, 1)) * 100)}%` }}/></div><button className="text-button spaced" onClick={cancelBulk}>Cancel</button></>}{bulkJob?.status === 'cancelled' && <p className="hint">Bulk summary cancelled.</p>}{bulkJob?.status === 'error' && <p className="error-card" role="alert">{bulkJob.error}</p>}{bulkJob?.status === 'done' && bulkJob.result && <><p className="hint">AI-generated from {bulkJob.result.reviews.length} reviews</p><blockquote><p>{bulkJob.result.summary}</p></blockquote><CopyButton text={bulkJob.result.summary}/></>}</div></section>}
    {tab === 'reviews' && <section className="panel history-panel"><Heading step="05" title="Recent summaries"/>{!activity.length ? <p className="hint">Past summaries will appear here.</p> : <ul className="activity-list">{activity.map(item => <li key={item.id}><span className="status-pill">{item.method === 'generative_bulk' ? 'bulk' : 'single'}</span><strong>{label(item.category)}</strong><p>{item.summary}</p><small>{new Date(item.createdAt).toLocaleString()} · {item.reviews.length} review{item.reviews.length === 1 ? '' : 's'}</small></li>)}</ul>}</section>}
    {tab === 'preferences' && <><section className="workspace"><div className="panel form-panel"><Heading step="01" title="Product preferences"/><p className="hint">Use the product facts entered in Product studio to record an interaction. Scores count views (1), likes (2), and purchases (3). This is an explainable baseline, not a trained prediction model.</p><Field label="Interaction"><select value={action} onChange={event => setAction(event.target.value)}><option value="view">Viewed</option><option value="like">Liked</option><option value="purchase">Purchased</option></select></Field><div className="actions"><button className="secondary" disabled={Boolean(busy)} onClick={() => { if (!form.subcategory.trim() || !form.color.trim()) { setError('Enter a subcategory and color in Product studio first.'); return; } setEvents([...events,{ action, product: productFrom(form) }]); setProfile(null); setRecommendations(null); setNotice('Product interaction added.'); }}>Add current product</button><button className="text-button" disabled={Boolean(busy)} onClick={() => { setEvents([]); setProfile(null); setRecommendations(null); }}>Clear interactions</button></div><ul>{events.map((event,index) => <li key={index}>{event.action}: {event.product.attributes.color} {event.product.subcategory}</li>)}</ul><button className="primary" disabled={Boolean(busy) || !events.length} onClick={() => run('Calculating preferences', async () => { setProfile(await predictPreferences(events)); setRecommendations(null); })}>Calculate preferences</button>{profile && <div className="spaced"><h3>Recorded preferences</h3>{profile.preferences.map(item => <p key={item.field}><strong>{label(item.field)}:</strong> {item.values.map(value => `${value.value} (${value.score})`).join(', ')}</p>)}</div>}</div><div className="panel form-panel"><Heading step="02" title="Recommended products"/><p className="hint">Matches come from your approved product copy. Explanations use the exact matching attributes.</p><button className="primary" disabled={Boolean(busy) || !profile} onClick={() => run('Finding matches', async () => setRecommendations(await recommend(profile.id)))}>Find product matches</button>{recommendations && <><p className="hint">Checked {recommendations.catalogCount} approved products.</p>{!recommendations.recommendations.length && <p>No matches yet. Approve a product with matching facts in Product studio.</p>}{recommendations.recommendations.map(item => <article className="match-card" key={item.id}><h3>{item.output.title}</h3><p>{item.output.description}</p><p className="match-reason">{item.explanation}</p><small>Match score: {item.score}</small></article>)}</>}</div></section></>}
    {tab === 'catalog' && <section className="panel history-panel"><Heading step="01" title="Product catalog"/><p className="hint">Approved product copy only — the same catalog used for preference matching. Up to 15 per category.</p>{!catalog && <p className="hint">Loading…</p>}{catalog && ['shirt','pants','shoe'].map(category => <div className="catalog-section" key={category}><h3 className="catalog-section-title">{categoryLabels[category]} <small>({catalog[category].length})</small></h3>{!catalog[category].length ? <p className="no-data">No approved {categoryLabels[category].toLowerCase()} yet.</p> : <div className="grid catalog-grid">{catalog[category].map(item => <article className="match-card catalog-card" key={item.id}><CategoryIcon category={category}/><h3>{item.approvedOutput.title}</h3><p>{item.approvedOutput.description}</p><small>{item.subcategory} · {label(item.audience)} · approved {new Date(item.approvedAt).toLocaleDateString()}</small></article>)}</div>}</div>)}</section>}
    {tab === 'shop' && <Shop/>}
    {tab === 'performance' && <section className="panel history-panel"><Heading step="01" title="Review-summarization adapter — training & evaluation"/><p className="hint">Read live from the stored evaluation files under docs/records/review-summarization-module/ — not hardcoded numbers. ROUGE-L is word-overlap against one fixed reference sentence; grounded rate is whether the output only stated facts actually present in the source reviews.</p>{!performance && <p className="hint">Loading…</p>}{performance && <div className="table-wrap"><table><thead><tr><th>Stage</th><th>Dataset</th><th>Records</th><th>ROUGE-L</th><th>Grounded rate</th><th>Invented claims</th></tr></thead><tbody>{performance.map((row,index) => <tr key={index}>{row.error ? <td colSpan={6} className="no-data">{row.stage} · {row.dataset}: {row.error}</td> : <><td>{row.stage}</td><td>{row.dataset}</td><td>{row.records}</td><td>{row.average_rouge_l.toFixed(4)}</td><td>{Math.round(row.grounded_rate * 100)}%</td><td>{row.invented_inference_word_count}</td></>}</tr>)}</tbody></table></div>}</section>}
  </main>;
}
function Field({ label: text, required, children }) { return <label className="field"><span>{text}{required && <b>*</b>}</span>{children}</label>; }
function Heading({ step, title }) { return <div className="section-heading"><div>{step && <span className="step">{step}</span>}<h2>{title}</h2></div></div>; }
function Status({ name, value }) { return <div className="status"><i className={value === 'ok' ? 'online' : ''}/><span>{name}<small>{value}</small></span></div>; }
// Dummy placeholder art, one per category -- approved copy has no stored
// product photo (only photo-mode generation ever touches an image, and
// that's not persisted per catalog item), so every card in a category
// shows this same generic silhouette rather than nothing at all.
const CATEGORY_ICONS = {
  shirt: <path d="M35 20 L50 10 L65 20 L85 15 L95 35 L80 42 L80 90 L20 90 L20 42 L5 35 L15 15 Z"/>,
  pants: <path d="M25 10 H75 L78 90 L58 90 L50 40 L42 90 L22 90 Z"/>,
  shoe: <path d="M15 70 H30 V45 C30 35 40 30 50 32 L75 40 C88 44 92 55 90 65 L90 75 H15 Z"/>,
};
function CategoryIcon({ category }) {
  return <svg className="category-icon" viewBox="0 0 100 100" width="56" height="56" fill="currentColor" aria-hidden="true">{CATEGORY_ICONS[category]}</svg>;
}
function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  return <button type="button" className="text-button" onClick={() => {
    navigator.clipboard?.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }).catch(() => {});
  }}>{copied ? 'Copied' : 'Copy'}</button>;
}
function wordsOf(text) { return String(text).toLowerCase().replace(/[’']/g, '').replace(/[^\p{L}\p{N}]+/gu, ' ').trim().split(/\s+/).filter(Boolean); }
function factWords(result) {
  const values = [result.category, result.subcategory, result.audience, ...Object.values(result.attributes || {}).flat()].filter(Boolean);
  const words = new Set();
  for (const value of values) for (const word of wordsOf(value)) { words.add(word); words.add(`${word}s`); if (word.endsWith('s')) words.add(word.slice(0, -1)); }
  return words;
}
function GroundedText({ text, facts }) {
  return String(text).split(/(\s+)/).map((piece, index) => {
    const clean = piece.toLowerCase().replace(/[’']/g, '').replace(/[^\p{L}\p{N}]+/gu, '');
    return clean && facts.has(clean) ? <mark key={index}>{piece}</mark> : piece;
  });
}
