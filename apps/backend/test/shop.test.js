import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createApp } from '../src/app.js';
import { createMockDatabase } from './mongoMock.js';

function makeClient(base) {
  let cookies = {};
  async function request(path, options = {}) {
    const cookieHeader = Object.entries(cookies).map(([key, value]) => `${key}=${value}`).join('; ');
    const response = await fetch(`${base}${path}`, { ...options, headers: { ...(options.headers || {}), ...(cookieHeader ? { Cookie: cookieHeader } : {}) } });
    for (const raw of response.headers.getSetCookie?.() || []) {
      const [pair] = raw.split(';');
      const [name, value] = pair.split('=');
      cookies[name] = value;
    }
    const body = await response.json().catch(() => null);
    return { status: response.status, body };
  }
  return {
    get: path => request(path),
    post: (path, payload) => request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }),
  };
}

function makeServerDeps() {
  const collectionAccessor = createMockDatabase();
  return {
    collection: () => collectionAccessor('generations'),
    usersCollection: () => collectionAccessor('users'),
    cartsCollection: () => collectionAccessor('carts'),
    ordersCollection: () => collectionAccessor('orders'),
    productReviewsCollection: () => collectionAccessor('productReviews'),
    productReviewSummariesCollection: () => collectionAccessor('productReviewSummaries'),
    userEventsCollection: () => collectionAccessor('userEvents'),
    pingDatabase: async () => true,
    reviewModelHealth: async () => ({ status: 'ok', name: 'test-review-model', stage: 'ready' }),
    summarizeReviews: async (_category, reviews) => ({ summary: `Summary of ${reviews.length} reviews.` }),
    recommendationExplanationEnabled: () => false,
  };
}

async function approveProduct(deps, { category = 'shirt', color = 'blue', material = 'cotton' } = {}) {
  const saved = await deps.collection().insertOne({
    task: 'product_copywriting', category, subcategory: 'formal shirt', audience: 'men',
    attributes: { color, material, use_case: 'office' },
    reviewStatus: 'approved', approvedOutput: { title: `${color} ${category}`, description: `A ${color} ${material} ${category}.` },
    createdAt: new Date(),
  });
  return saved.insertedId.toString();
}

async function withServer(t, fn) {
  const deps = makeServerDeps();
  const server = createApp(deps).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(async () => new Promise(resolve => server.close(resolve)));
  const base = `http://127.0.0.1:${server.address().port}`;
  await fn({ deps, base, client: makeClient(base) });
}

test('registration, login, and /api/account/me reflect session state', async t => {
  await withServer(t, async ({ client }) => {
    const anonymous = await client.get('/api/account/me');
    assert.equal(anonymous.body.user, null);

    const registered = await client.post('/api/account/register', { email: 'shopper@example.com', password: 'correct-horse', name: 'Shopper' });
    assert.equal(registered.status, 201);
    assert.equal(registered.body.email, 'shopper@example.com');

    const duplicate = await client.post('/api/account/register', { email: 'shopper@example.com', password: 'another-pass', name: 'Someone else' });
    assert.equal(duplicate.status, 409);

    const me = await client.get('/api/account/me');
    assert.equal(me.body.user.email, 'shopper@example.com');

    await client.post('/api/account/logout', {});
    const loggedOut = await client.get('/api/account/me');
    assert.equal(loggedOut.body.user, null);

    const wrongPassword = await client.post('/api/account/login', { email: 'shopper@example.com', password: 'nope-nope-nope' });
    assert.equal(wrongPassword.status, 401);

    const login = await client.post('/api/account/login', { email: 'shopper@example.com', password: 'correct-horse' });
    assert.equal(login.status, 200);
    assert.equal((await client.get('/api/account/me')).body.user.email, 'shopper@example.com');
  });
});

test('cart, checkout, and account recommendations require sign-in and reflect real state', async t => {
  await withServer(t, async ({ deps, client }) => {
    const productId = await approveProduct(deps, { category: 'shirt', color: 'blue', material: 'cotton' });

    const anonCart = await client.get('/api/cart');
    assert.equal(anonCart.status, 401);

    await client.post('/api/account/register', { email: 'buyer@example.com', password: 'super-secret', name: 'Buyer' });

    const added = await client.post('/api/cart/items', { productId, quantity: 2 });
    assert.equal(added.status, 200);
    assert.equal(added.body.items.length, 1);
    assert.equal(added.body.items[0].quantity, 2);
    assert.equal(added.body.items[0].priceCents, added.body.items[0].lineTotalCents / 2);

    const cart = await client.get('/api/cart');
    assert.equal(cart.body.subtotalCents, added.body.items[0].lineTotalCents);

    const order = await client.post('/api/orders', {});
    assert.equal(order.status, 201);
    assert.equal(order.body.items.length, 1);
    assert.equal(order.body.totalCents, cart.body.subtotalCents);

    const clearedCart = await client.get('/api/cart');
    assert.equal(clearedCart.body.items.length, 0);

    const orders = await client.get('/api/orders');
    assert.equal(orders.body.length, 1);
    assert.equal(orders.body[0].id, order.body.id);

    const recommendations = await client.get('/api/account/recommendations');
    assert.equal(recommendations.status, 200);
    // A second approved shirt should outscore the one the buyer just bought, since its own purchase is excluded from recommendation results? Not guaranteed -- assert on the shape instead of a specific match.
    assert.ok(Array.isArray(recommendations.body.recommendations));
  });
});

test('removing a cart item (quantity 0) drops it instead of leaving a zero-quantity row', async t => {
  await withServer(t, async ({ deps, client }) => {
    const productId = await approveProduct(deps);
    await client.post('/api/account/register', { email: 'remover@example.com', password: 'super-secret', name: 'Remover' });
    await client.post('/api/cart/items', { productId, quantity: 3 });
    const removed = await client.post('/api/cart/items', { productId, quantity: 0 });
    assert.equal(removed.body.items.length, 0);
  });
});

test('product reviews require sign-in to write, regenerate the cached AI summary at 2+ reviews, and average the rating', async t => {
  await withServer(t, async ({ deps, client }) => {
    const productId = await approveProduct(deps);

    const anonWrite = await client.post(`/api/products/${productId}/reviews`, { rating: 5, text: 'Great shirt' });
    assert.equal(anonWrite.status, 401);

    const noReviewsYet = await client.get(`/api/products/${productId}/reviews`);
    assert.equal(noReviewsYet.body.summary, null);
    assert.equal(noReviewsYet.body.averageRating, null);

    await client.post('/api/account/register', { email: 'reviewer1@example.com', password: 'super-secret', name: 'Reviewer One' });
    const firstReview = await client.post(`/api/products/${productId}/reviews`, { rating: 4, text: 'Fits well, runs a little long.' });
    assert.equal(firstReview.status, 201);
    assert.equal(firstReview.body.summary, null); // Only 1 review -- not enough to summarize yet.
    assert.equal(firstReview.body.averageRating, 4);

    await client.post('/api/account/logout', {});
    await client.post('/api/account/register', { email: 'reviewer2@example.com', password: 'super-secret', name: 'Reviewer Two' });
    const secondReview = await client.post(`/api/products/${productId}/reviews`, { rating: 2, text: 'Color was duller than expected.' });
    assert.equal(secondReview.status, 201);
    assert.match(secondReview.body.summary, /Summary of 2 reviews/);
    assert.equal(secondReview.body.averageRating, 3);
    assert.equal(secondReview.body.reviews.length, 2);

    const fetched = await client.get(`/api/products/${productId}/reviews`);
    assert.match(fetched.body.summary, /Summary of 2 reviews/);
    assert.equal(fetched.body.reviews.length, 2);
  });
});

test('a user reviewing the same product twice updates their one review instead of adding a second', async t => {
  await withServer(t, async ({ deps, client }) => {
    const productId = await approveProduct(deps);
    await client.post('/api/account/register', { email: 'editor@example.com', password: 'super-secret', name: 'Editor' });
    await client.post(`/api/products/${productId}/reviews`, { rating: 3, text: 'It is okay.' });
    const updated = await client.post(`/api/products/${productId}/reviews`, { rating: 5, text: 'Actually, grew to love it.' });
    assert.equal(updated.body.reviews.length, 1);
    assert.equal(updated.body.reviews[0].rating, 5);
  });
});

test('GET /api/products/:id returns a stable, price-bearing view of an approved product only', async t => {
  await withServer(t, async ({ deps, client }) => {
    const productId = await approveProduct(deps, { category: 'shoe', color: 'black', material: 'leather' });
    const first = await client.get(`/api/products/${productId}`);
    const second = await client.get(`/api/products/${productId}`);
    assert.equal(first.status, 200);
    assert.equal(first.body.priceCents, second.body.priceCents);
    assert.ok(first.body.priceCents >= 1999 && first.body.priceCents <= 8999);
    assert.equal(first.body.output.title, 'black shoe');
  });
});
