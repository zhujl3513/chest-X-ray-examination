import sqlite3
import hashlib

DB = "E:/biyesheji/sqlite/pneumonia_db.sqlite"
conn = sqlite3.connect(DB)
cur = conn.cursor()

# Check if test user exists
cur.execute("SELECT id FROM users WHERE username=?", ("edge_test",))
row = cur.fetchone()
if row:
    print(f"Test user exists: id={row[0]}")
else:
    pw = hashlib.sha256("test123456".encode()).hexdigest()
    cur.execute(
        "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
        ("edge_test", "edge_test@test.com", pw)
    )
    conn.commit()
    print(f"Created test user: edge_test / test123456")

# Also create a second test user with records from junlin
# Copy some records from junlin to edge_test so we can test viewing
cur.execute("SELECT id FROM users WHERE username=?", ("junlin",))
junlin_row = cur.fetchone()
if junlin_row:
    junlin_id = junlin_row[0]
    cur.execute("SELECT COUNT(*) FROM analysis_records WHERE user_id=?", (junlin_id,))
    count = cur.fetchone()[0]
    print(f"junlin has {count} records")

conn.close()
print("Done")