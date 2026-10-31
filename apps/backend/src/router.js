// Single entry point that dispatches a request to whichever task module
// handles it ('product_copywriting', 'review_summarization', etc.),
// instead of each task only being reachable by knowing its own dedicated
// REST route. app.js builds the actual registry (it owns the parse/run
// functions, since those close over deps, the DB collection, and bulk-job
// state) -- this file only owns what's supported and the error for what
// isn't, so that rule has one place to live.
export const SUPPORTED_TASKS = Object.freeze([
  'product_copywriting',
  'review_summarization',
  'review_summarization_bulk',
  'preference_prediction',
  'recommendations',
]);

export class UnsupportedTaskError extends Error {
  constructor(task) {
    super(`Unsupported task "${task}". Supported tasks: ${SUPPORTED_TASKS.join(', ')}`);
    this.status = 400;
  }
}

export async function routeTask(registry, task, payload) {
  if (typeof task !== 'string' || !Object.hasOwn(registry, task)) throw new UnsupportedTaskError(task);
  return registry[task](payload);
}
