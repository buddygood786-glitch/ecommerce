import { createHash, createHmac, timingSafeEqual } from 'node:crypto';

const SESSION_COOKIE = 'promoterx_session';
const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000;

function sign(value, secret) {
  return createHmac('sha256', secret).update(value).digest('base64url');
}

function createSessionToken(secret) {
  const expires = Date.now() + SESSION_TTL_MS;
  const payload = `${expires}`;
  return `${payload}.${sign(payload, secret)}`;
}

function verifySessionToken(token, secret) {
  if (!token || typeof token !== 'string') return false;
  const [payload, signature] = token.split('.');
  if (!payload || !signature) return false;
  const expected = sign(payload, secret);
  const a = Buffer.from(signature);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !timingSafeEqual(a, b)) return false;
  return Number(payload) > Date.now();
}

function parseCookies(header) {
  const cookies = {};
  if (!header) return cookies;
  for (const part of header.split(';')) {
    const index = part.indexOf('=');
    if (index === -1) continue;
    cookies[part.slice(0, index).trim()] = decodeURIComponent(part.slice(index + 1).trim());
  }
  return cookies;
}

function passwordsMatch(supplied, expected) {
  // Hash both sides first so timingSafeEqual always compares equal-length
  // buffers (it throws on a length mismatch, which would otherwise leak the
  // real password's length to a timing side-channel).
  if (typeof supplied !== 'string' || !supplied) return false;
  const a = createHash('sha256').update(supplied).digest();
  const b = createHash('sha256').update(expected).digest();
  return timingSafeEqual(a, b);
}

// Auth is entirely opt-in: with no APP_PASSWORD configured, every route below
// is left unprotected (the app's existing local/dev/test behavior). Set
// APP_PASSWORD before exposing this app beyond localhost.
export function installAuth(app, secret) {
  if (!secret) return;
  const cookieOptions = (req) => ({
    httpOnly: true,
    sameSite: 'lax',
    secure: req.secure,
    maxAge: SESSION_TTL_MS,
    path: '/',
  });
  const setCookie = (res, name, value, options) => {
    const parts = [`${name}=${encodeURIComponent(value)}`, `Max-Age=${Math.floor(options.maxAge / 1000)}`, `Path=${options.path}`, 'HttpOnly', `SameSite=${options.sameSite[0].toUpperCase()}${options.sameSite.slice(1)}`];
    if (options.secure) parts.push('Secure');
    res.append('Set-Cookie', parts.join('; '));
  };
  app.post('/api/login', (req, res) => {
    const { password } = req.body || {};
    if (!passwordsMatch(password, secret)) return res.status(401).json({ error: 'Incorrect password' });
    setCookie(res, SESSION_COOKIE, createSessionToken(secret), cookieOptions(req));
    res.json({ ok: true });
  });
  app.post('/api/logout', (req, res) => {
    setCookie(res, SESSION_COOKIE, '', { ...cookieOptions(req), maxAge: 0 });
    res.json({ ok: true });
  });
  app.use('/api', (req, res, next) => {
    // This gate is the team's shared admin password, separate from
    // per-user shop accounts (userAccounts.js). Shop sign-in/sign-up must
    // stay reachable even when this gate is on, or a real customer could
    // never log in without knowing the team's shared secret.
    if (req.path === '/login' || req.path.startsWith('/account/')) return next();
    const cookies = parseCookies(req.headers.cookie);
    if (!verifySessionToken(cookies[SESSION_COOKIE], secret)) return res.status(401).json({ error: 'Authentication required' });
    next();
  });
}
