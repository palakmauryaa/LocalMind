from pymongo import MongoClient

client = MongoClient(
    "mongodb://127.0.0.1:27017/",
    serverSelectionTimeoutMS=5000
)

db = client["localmind"]
conversations = db["conversations"]

if __name__ == "__main__":
    client.admin.command("ping")
    print("MongoDB connected successfully!")