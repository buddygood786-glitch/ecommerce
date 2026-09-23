import { MongoClient } from "mongodb";

let client;
let database;

export async function connectDatabase() {
  if (database) return database;
  client = new MongoClient(process.env.MONGODB_URI || "mongodb://127.0.0.1:27017", {
    serverSelectionTimeoutMS: 5000,
  });
  await client.connect();
  database = client.db(process.env.MONGODB_DATABASE || "promoterx");
  const collection = database.collection("generations");
  await collection.createIndex({ createdAt: -1 });
  await collection.createIndex({ category: 1, createdAt: -1 });
  return database;
}

export function generationsCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("generations");
}

export async function pingDatabase() {
  if (!database) return false;
  await database.command({ ping: 1 });
  return true;
}

export async function closeDatabase() {
  if (client) await client.close();
  client = undefined;
  database = undefined;
}
