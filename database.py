from pymongo import MongoClient
import os

MONGO_URI = os.getenv(
    "LOCALMIND_MONGO_URI",
    "mongodb://127.0.0.1:27017/"
)

client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000,
    tz_aware=True
)

db = client["localmind"]
conversations = db["conversations"]

if __name__ == "__main__":
    client.admin.command("ping")
    print("MongoDB connected successfully!")