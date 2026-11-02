import 'dotenv/config';
import { createApp } from './app.js';
import { closeDatabase, connectDatabase } from './db.js';
const port = Number(process.env.PORT || 3000);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid PORT');
await connectDatabase();
const server = createApp().listen(port, '127.0.0.1', () => console.log(`PromoterX API listening on http://127.0.0.1:${port}`));
let stopping = false;
function shutdown() {
  if (stopping) return;
  stopping = true;
  const timeout = setTimeout(() => process.exit(1), 10000).unref();
  server.close(async () => { await closeDatabase(); clearTimeout(timeout); process.exit(0); });
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
