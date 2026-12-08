import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from neo4j import GraphDatabase

load_dotenv()


def test_qdrant_local():
    print("🔍 Testing Qdrant Local Disk Storage...")
    storage_path = os.getenv("QDRANT_STORAGE_PATH", "./data/qdrant_db")
    try:
        client = QdrantClient(path=storage_path)
        collections = client.get_collections()
        print(f"✅ Qdrant Local DB active! Data stored in: '{storage_path}'")
        return True
    except Exception as e:
        print(f"❌ Qdrant Local DB Error: {e}")
        return False


def test_neo4j_aura():
    print("🔍 Testing Neo4j AuraDB Cloud Connection...")
    raw_uri = os.getenv("NEO4J_URI", "")
    raw_user = os.getenv("NEO4J_USER", "neo4j")
    raw_password = os.getenv("NEO4J_PASSWORD", "")

    # Strip quotes and extra spaces
    uri = raw_uri.strip().strip('"').strip("'")
    user = raw_user.strip().strip('"').strip("'")
    password = raw_password.strip().strip('"').strip("'")

    if not uri or "YOUR_INSTANCE_ID" in uri:
        print("⚠️ Neo4j URI missing or not configured in .env file.")
        return False

    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            result = session.run("RETURN 'Neo4j AuraDB Connected Successfully!' AS msg")
            record = result.single()
            print(f"✅ {record['msg']}")
        driver.close()
        return True
    except Exception as e:
        print(f"❌ Neo4j AuraDB Connection Error: {e}")
        return False


if __name__ == "__main__":
    print("\n--- Running Non-Docker Database Connectivity Check ---")
    qdrant_ok = test_qdrant_local()
    neo4j_ok = test_neo4j_aura()

    if qdrant_ok and neo4j_ok:
        print("✨ BOTH DATABASES ARE ONLINE AND READY!\n")
    else:
        print("⚠️ Please check your .env credentials for Neo4j AuraDB.\n")