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
  await database.collection("users").createIndex({ email: 1 }, { unique: true });
  await database.collection("carts").createIndex({ userId: 1 }, { unique: true });
  await database.collection("orders").createIndex({ userId: 1, createdAt: -1 });
  await database.collection("productReviews").createIndex({ productId: 1, userId: 1 }, { unique: true });
  await database.collection("userEvents").createIndex({ userId: 1, createdAt: -1 });
  return database;
}

export function generationsCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("generations");
}
export function usersCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("users");
}
export function cartsCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("carts");
}
export function ordersCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("orders");
}
export function productReviewsCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("productReviews");
}
export function productReviewSummariesCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("productReviewSummaries");
}
export function userEventsCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("userEvents");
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
