import test from 'node:test';
import assert from 'node:assert/strict';
import { hashPassword, verifyPassword, createUserSessionToken, verifyUserSessionToken } from '../src/userAccounts.js';

test('hashPassword/verifyPassword round-trips and rejects wrong passwords', () => {
  const stored = hashPassword('correct horse battery staple');
  assert.equal(verifyPassword('correct horse battery staple', stored), true);
  assert.equal(verifyPassword('wrong password', stored), false);
});

test('hashPassword salts independently -- same password hashes differently each time', () => {
  const a = hashPassword('same password');
  const b = hashPassword('same password');
  assert.notEqual(a, b);
  assert.equal(verifyPassword('same password', a), true);
  assert.equal(verifyPassword('same password', b), true);
});

test('verifyPassword rejects malformed stored values instead of throwing', () => {
  assert.equal(verifyPassword('anything', 'not-a-valid-stored-hash'), false);
  assert.equal(verifyPassword('anything', ''), false);
  assert.equal(verifyPassword('anything', undefined), false);
});

test('user session token round-trips to the same user id', () => {
  const token = createUserSessionToken('user-123');
  assert.equal(verifyUserSessionToken(token), 'user-123');
});

test('user session token rejects tampering and garbage input', () => {
  const token = createUserSessionToken('user-123');
  const [userId, expires, signature] = token.split('.');
  const tampered = `${userId}-other.${expires}.${signature}`;
  assert.equal(verifyUserSessionToken(tampered), null);
  assert.equal(verifyUserSessionToken('garbage'), null);
  assert.equal(verifyUserSessionToken(''), null);
  assert.equal(verifyUserSessionToken(null), null);
});
