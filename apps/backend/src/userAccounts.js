// Customer accounts, separate from the single shared admin password in
// auth.js. That one gates the whole app with one secret for the team;
// this is real per-user sign-up/sign-in for the shop (password hashing,
// per-user signed sessions), independent of whether the admin gate is on.
import { randomBytes, pbkdf2Sync, createHmac, timingSafeEqual } from 'node:crypto';

const SESSION_COOKIE = 'promoterx_user_session';
const SESSION_TTL_MS = 30 * 24 * 60 * 60 * 1000;
const PBKDF2_ITERATIONS = 100_000;

export function hashPassword(password) {
  const salt = randomBytes(16).toString('hex');
  const hash = pbkdf2Sync(password, salt, PBKDF2_ITERATIONS, 64, 'sha256').toString('hex');
  return `${salt}:${hash}`;
}

export function verifyPassword(password, stored) {
  if (typeof stored !== 'string' || !stored.includes(':')) return false;
  const [salt, expectedHex] = stored.split(':');
  const expected = Buffer.from(expectedHex, 'hex');
  const actual = pbkdf2Sync(password, salt, PBKDF2_ITERATIONS, 64, 'sha256');
  return expected.length === actual.length && timingSafeEqual(expected, actual);
}

function sign(value, secret) {
  return createHmac('sha256', secret).update(value).digest('base64url');
}

// Secret falls back to a fixed dev string, not a random one generated at
// boot: a random secret would invalidate every session (and silently log
// everyone out) on every restart, which `node --watch` triggers on each
// file save during development. Set USER_SESSION_SECRET in any real
// deployment.
const SESSION_SECRET = process.env.USER_SESSION_SECRET || 'promoterx-dev-user-session-secret';

export function createUserSessionToken(userId) {
  const expires = Date.now() + SESSION_TTL_MS;
  const payload = `${userId}.${expires}`;
  return `${payload}.${sign(payload, SESSION_SECRET)}`;
}

export function verifyUserSessionToken(token) {
  if (!token || typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [userId, expires, signature] = parts;
  const payload = `${userId}.${expires}`;
  const expected = sign(payload, SESSION_SECRET);
  const a = Buffer.from(signature);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !timingSafeEqual(a, b)) return null;
  if (Number(expires) <= Date.now()) return null;
  return userId;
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

export function setUserSessionCookie(res, req, userId) {
  const parts = [`${SESSION_COOKIE}=${encodeURIComponent(createUserSessionToken(userId))}`, `Max-Age=${Math.floor(SESSION_TTL_MS / 1000)}`, 'Path=/', 'HttpOnly', 'SameSite=Lax'];
  if (req.secure) parts.push('Secure');
  res.append('Set-Cookie', parts.join('; '));
}

export function clearUserSessionCookie(res, req) {
  const parts = [`${SESSION_COOKIE}=`, 'Max-Age=0', 'Path=/', 'HttpOnly', 'SameSite=Lax'];
  if (req.secure) parts.push('Secure');
  res.append('Set-Cookie', parts.join('; '));
}

export function currentUserId(req) {
  const cookies = parseCookies(req.headers.cookie);
  return verifyUserSessionToken(cookies[SESSION_COOKIE]);
}
