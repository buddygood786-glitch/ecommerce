import { ObjectId } from 'mongodb';

function filterFields(query) {
  const fields = {};
  for (const [key, value] of Object.entries(query)) if (!value || typeof value !== 'object' || value instanceof ObjectId) fields[key] = value;
  return fields;
}

function matches(record, query) {
  return Object.entries(query).every(([key, value]) => {
    if (value && typeof value === 'object' && !(value instanceof ObjectId)) {
      if (Array.isArray(value.$in)) return value.$in.some(candidate => String(candidate) === String(record[key]));
      if ('$lt' in value) return record[key] < value.$lt;
      return false;
    }
    return String(record[key]) === String(value);
  });
}

// A minimal stand-in for the MongoDB driver, just capable enough for the
// operations app.js actually issues (insertOne/findOne/find+sort+limit/
// updateOne+upsert/findOneAndUpdate+upsert). One in-memory store per
// collection name, shared across every collection() accessor a test asks
// for from the same createMockDatabase() call -- so cross-collection
// lookups (e.g. the shop reading product docs while writing to carts)
// behave like they would against a real database.
export function createMockDatabase(seed = {}) {
  const stores = new Map(Object.entries(seed).map(([name, records]) => [name, records]));
  function store(name) {
    if (!stores.has(name)) stores.set(name, []);
    return stores.get(name);
  }
  return function collectionAccessor(name) {
    const records = store(name);
    return {
      insertOne: async document => {
        const _id = document._id || new ObjectId();
        records.push({ ...document, _id });
        return { insertedId: _id };
      },
      findOne: async (query = {}) => records.find(record => matches(record, query)) || null,
      find: (query = {}) => {
        let limit = Infinity;
        let sortSpec = null;
        const cursor = {
          sort(spec) { sortSpec = spec; return this; },
          limit(value) { limit = value; return this; },
          toArray: async () => {
            let results = records.filter(record => matches(record, query));
            if (sortSpec) {
              const [[key, dir]] = Object.entries(sortSpec);
              results = [...results].sort((a, b) => (a[key] < b[key] ? -1 : a[key] > b[key] ? 1 : 0) * dir);
            }
            return results.slice(0, limit);
          },
        };
        return cursor;
      },
      updateOne: async (query, update, options = {}) => {
        let record = records.find(r => matches(r, query));
        if (!record && options.upsert) { record = { _id: new ObjectId(), ...filterFields(query) }; records.push(record); }
        if (record && update.$set) Object.assign(record, update.$set);
        if (record && update.$inc) for (const [key, amount] of Object.entries(update.$inc)) record[key] = (record[key] || 0) + amount;
        return { matchedCount: record ? 1 : 0 };
      },
      findOneAndUpdate: async (query, update, options = {}) => {
        let record = records.find(r => matches(r, query));
        let created = false;
        if (!record && options.upsert) {
          // Real MongoDB copies the filter's own equality fields into a
          // newly-inserted upsert document even when the update doesn't
          // repeat them in $set -- replicate that here, or app code that
          // relies on it (correctly, against a real database) breaks only
          // under this mock.
          record = { _id: new ObjectId(), ...filterFields(query) };
          records.push(record);
          created = true;
        }
        if (!record) return null;
        if (created && update.$setOnInsert) Object.assign(record, update.$setOnInsert);
        if (update.$set) Object.assign(record, update.$set);
        if (update.$inc) for (const [key, amount] of Object.entries(update.$inc)) record[key] = (record[key] || 0) + amount;
        return record;
      },
      countDocuments: async (query = {}) => records.filter(record => matches(record, query)).length,
    };
  };
}
