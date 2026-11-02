import { useEffect, useState } from 'react';
import { getAccount, registerAccount, loginAccount, logoutAccount, getCatalog, getProduct, viewProduct, getProductReviews, submitProductReview, getCart, setCartItem, checkout, getOrders, getAccountRecommendations } from './api.js';

const money = cents => `$${(cents / 100).toFixed(2)}`;
const label = value => value.replaceAll('_', ' ').replace(/^./, char => char.toUpperCase());
const categoryLabels = { shirt: 'Shirts', pants: 'Pants', shoe: 'Shoes' };

export default function Shop() {
  const [account, setAccount] = useState(undefined); // undefined = loading, null = signed out
  const [authMode, setAuthMode] = useState('login');
  const [authForm, setAuthForm] = useState({ email: '', password: '', name: '' });
  const [authError, setAuthError] = useState('');
  const [authBusy, setAuthBusy] = useState(false);
  const [view, setView] = useState('browse');
  const [category, setCategory] = useState('');
  const [products, setProducts] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [selected, setSelected] = useState(null);
  const [reviewsState, setReviewsState] = useState(null);
  const [reviewForm, setReviewForm] = useState({ rating: 5, text: '' });
  const [cart, setCart] = useState(null);
  const [orders, setOrders] = useState(null);
  const [recommendations, setRecommendations] = useState(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  useEffect(() => { getAccount().then(result => setAccount(result.user)).catch(() => setAccount(null)); }, []);
  useEffect(() => {
    if (view !== 'browse') return;
    setProducts(null);
    getCatalog(category || undefined, 24).then(setProducts).catch(failure => setError(failure.message));
  }, [view, category]);
  useEffect(() => { if (account && view === 'cart') refreshCart(); }, [account, view]);
  useEffect(() => { if (account && view === 'orders') getOrders().then(setOrders).catch(failure => setError(failure.message)); }, [account, view]);
  useEffect(() => { if (account) getAccountRecommendations().then(setRecommendations).catch(() => {}); }, [account]);

  async function run(name, fn) {
    setBusy(name); setError(''); setNotice('');
    try { await fn(); } catch (failure) { setError(failure.message); }
    finally { setBusy(''); }
  }
  function refreshCart() { return getCart().then(setCart).catch(failure => setError(failure.message)); }

  async function handleAuth(event) {
    event.preventDefault();
    setAuthBusy(true); setAuthError('');
    try {
      const user = authMode === 'login' ? await loginAccount(authForm.email, authForm.password) : await registerAccount(authForm.email, authForm.password, authForm.name);
      setAccount(user); setAuthForm({ email: '', password: '', name: '' });
    } catch (failure) { setAuthError(failure.message); }
    finally { setAuthBusy(false); }
  }
  function handleSignOut() { logoutAccount().catch(() => {}).finally(() => { setAccount(null); setCart(null); setOrders(null); setRecommendations(null); setView('browse'); }); }

  async function openProduct(id) {
    await run('Loading product', async () => {
      const [product, reviews] = await Promise.all([getProduct(id), getProductReviews(id)]);
      setSelected(product); setReviewsState(reviews); setSelectedId(id); setView('product');
      viewProduct(id).catch(() => {});
    });
  }
  async function addToCart(id, quantity = 1) {
    await run('Adding to cart', async () => {
      const current = cart?.items.find(item => item.productId === id)?.quantity || 0;
      setCart(await setCartItem(id, current + quantity));
      setNotice('Added to cart.');
    });
  }
  async function changeQuantity(id, quantity) {
    await run('Updating cart', async () => setCart(await setCartItem(id, Math.max(0, quantity))));
  }
  async function submitReview(event) {
    event.preventDefault();
    await run('Submitting review', async () => {
      setReviewsState(await submitProductReview(selectedId, Number(reviewForm.rating), reviewForm.text));
      setReviewForm({ rating: 5, text: '' });
      setNotice('Review saved.');
    });
  }
  async function placeOrder() {
    await run('Placing order', async () => {
      await checkout();
      setCart({ items: [], subtotalCents: 0 });
      setNotice('Order placed.');
      setView('orders');
      getOrders().then(setOrders).catch(() => {});
      getAccountRecommendations().then(setRecommendations).catch(() => {});
    });
  }

  if (account === undefined) return null;
  if (!account) return <section className="panel form-panel shop-auth">
    <div className="section-heading"><h2>{authMode === 'login' ? 'Sign in' : 'Create your account'}</h2></div>
    <form onSubmit={handleAuth}>
      {authMode === 'register' && <Field label="Name"><input required maxLength={120} value={authForm.name} onChange={event => setAuthForm({ ...authForm, name: event.target.value })}/></Field>}
      <Field label="Email"><input type="email" required maxLength={200} value={authForm.email} onChange={event => setAuthForm({ ...authForm, email: event.target.value })}/></Field>
      <Field label="Password"><input type="password" required minLength={8} maxLength={200} value={authForm.password} onChange={event => setAuthForm({ ...authForm, password: event.target.value })}/></Field>
      {authError && <div className="error-card" role="alert">{authError}</div>}
      <div className="actions"><button className="primary" disabled={authBusy}>{authMode === 'login' ? 'Sign in' : 'Create account'}</button>
        <button type="button" className="text-button" onClick={() => { setAuthMode(authMode === 'login' ? 'register' : 'login'); setAuthError(''); }}>{authMode === 'login' ? 'Need an account? Register' : 'Have an account? Sign in'}</button></div>
    </form>
  </section>;

  return <section className="shop">
    <div className="toolbar"><nav aria-label="Shop"><button className={view === 'browse' ? 'active' : ''} onClick={() => setView('browse')}>Browse</button><button className={view === 'cart' ? 'active' : ''} onClick={() => setView('cart')}>Cart{cart?.items.length ? ` (${cart.items.length})` : ''}</button><button className={view === 'orders' ? 'active' : ''} onClick={() => setView('orders')}>Orders</button></nav><span className="runtime-label">Signed in as {account.name}</span><button className="text-button" onClick={handleSignOut}>Sign out</button></div>
    {error && <div className="error-card global-message" role="alert">{error}</div>}
    {notice && <div className="notice global-message" role="status">{notice}</div>}
    {busy && <div className="notice global-message" role="status">{busy}…</div>}

    {view === 'browse' && <>
      {recommendations?.recommendations?.length > 0 && <div className="panel history-panel">
        <Heading title="Recommended for you"/>
        <p className="hint">Based on products you've viewed, added to cart, or bought.</p>
        <div className="grid catalog-grid">{recommendations.recommendations.map(item => <article className="match-card catalog-card" key={item.id}><h3>{item.output.title}</h3><p>{item.output.description}</p>{item.output.recommendedFor && <p><strong>Recommended for:</strong> {item.output.recommendedFor}</p>}<p className="match-reason">{item.explanation}</p><button className="secondary" disabled={Boolean(busy)} onClick={() => openProduct(item.id)}>View</button></article>)}</div>
      </div>}
      <div className="panel history-panel">
        <Heading title="Shop"/>
        <div className="actions"><button className={!category ? 'primary' : 'secondary'} onClick={() => setCategory('')}>All</button>{['shirt','pants','shoe'].map(value => <button key={value} className={category === value ? 'primary' : 'secondary'} onClick={() => setCategory(value)}>{categoryLabels[value]}</button>)}</div>
        {!products && <p className="hint">Loading…</p>}
        {products && !products.length && <p className="no-data">No products available yet.</p>}
        {products && <div className="grid catalog-grid">{products.map(item => <article className="match-card catalog-card" key={item.id}><h3>{item.approvedOutput.title}</h3><p>{item.approvedOutput.description}</p>{item.approvedOutput.recommendedFor && <p><strong>Recommended for:</strong> {item.approvedOutput.recommendedFor}</p>}<strong className="shop-price">{money(item.priceCents)}</strong><div className="actions"><button className="secondary" disabled={Boolean(busy)} onClick={() => openProduct(item.id)}>View</button><button className="primary" disabled={Boolean(busy)} onClick={() => addToCart(item.id)}>Add to cart</button></div></article>)}</div>}
      </div>
    </>}

    {view === 'product' && selected && <div className="panel history-panel">
      <button className="text-button" onClick={() => setView('browse')}>← Back to shop</button>
      <Heading title={selected.output.title}/>
      <p>{selected.output.description}</p>
      {selected.output.recommendedFor && <p><strong>Recommended for:</strong> {selected.output.recommendedFor}</p>}
      <p className="hint">{label(selected.category)} · {label(selected.subcategory)} · {label(selected.audience)}</p>
      <strong className="shop-price">{money(selected.priceCents)}</strong>
      <div className="actions"><button className="primary" disabled={Boolean(busy)} onClick={() => addToCart(selected.id)}>Add to cart</button></div>

      <div className="spaced">
        <h3>Customer reviews {reviewsState?.averageRating != null && <small>· {reviewsState.averageRating} / 5 average</small>}</h3>
        {reviewsState?.summary && <><p className="hint">AI-generated from the reviews below · not a direct quote</p><blockquote><p>{reviewsState.summary}</p></blockquote></>}
        {!reviewsState?.reviews.length && <p className="hint">No reviews yet. Be the first.</p>}
        <ul className="activity-list">{reviewsState?.reviews.map(review => <li key={review.id}><strong>{'★'.repeat(review.rating)}{'☆'.repeat(5 - review.rating)}</strong><p>{review.text}</p><small>{review.userName} · {new Date(review.createdAt).toLocaleDateString()}</small></li>)}</ul>
        <form onSubmit={submitReview} className="spaced">
          <Field label="Your rating"><select value={reviewForm.rating} onChange={event => setReviewForm({ ...reviewForm, rating: event.target.value })}>{[5,4,3,2,1].map(value => <option key={value} value={value}>{value} star{value === 1 ? '' : 's'}</option>)}</select></Field>
          <Field label="Your review"><textarea required maxLength={600} rows={3} value={reviewForm.text} onChange={event => setReviewForm({ ...reviewForm, text: event.target.value })} placeholder="What did you think?"/></Field>
          <div className="actions"><button className="primary" disabled={Boolean(busy) || !reviewForm.text.trim()}>Submit review</button></div>
        </form>
      </div>
    </div>}

    {view === 'cart' && <div className="panel history-panel">
      <Heading title="Your cart"/>
      {!cart && <p className="hint">Loading…</p>}
      {cart && !cart.items.length && <p className="no-data">Your cart is empty.</p>}
      {cart && cart.items.length > 0 && <>
        <ul className="activity-list">{cart.items.map(item => <li key={item.productId}><strong>{item.title}</strong><p>{money(item.priceCents)} each · line total {money(item.lineTotalCents)}</p>
          <div className="actions"><button className="secondary" disabled={Boolean(busy)} onClick={() => changeQuantity(item.productId, item.quantity - 1)}>−</button><span>{item.quantity}</span><button className="secondary" disabled={Boolean(busy)} onClick={() => changeQuantity(item.productId, item.quantity + 1)}>+</button><button className="text-button" disabled={Boolean(busy)} onClick={() => changeQuantity(item.productId, 0)}>Remove</button></div>
        </li>)}</ul>
        <p><strong>Subtotal: {money(cart.subtotalCents)}</strong></p>
        <div className="actions"><button className="primary" disabled={Boolean(busy)} onClick={placeOrder}>Place order</button></div>
      </>}
    </div>}

    {view === 'orders' && <div className="panel history-panel">
      <Heading title="Your orders"/>
      {!orders && <p className="hint">Loading…</p>}
      {orders && !orders.length && <p className="no-data">No orders yet.</p>}
      {orders && <ul className="activity-list">{orders.map(order => <li key={order.id}><strong>{money(order.totalCents)}</strong> · {order.items.length} item{order.items.length === 1 ? '' : 's'}<p>{order.items.map(item => `${item.title} ×${item.quantity}`).join(', ')}</p><small>{new Date(order.createdAt).toLocaleString()}</small></li>)}</ul>}
    </div>}
  </section>;
}
function Field({ label: text, children }) { return <label className="field"><span>{text}</span>{children}</label>; }
function Heading({ title }) { return <div className="section-heading"><h2>{title}</h2></div>; }
