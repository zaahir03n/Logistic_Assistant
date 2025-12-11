import sqlite3

def init_db():
    conn = sqlite3.connect("shipments.db")
    cur = conn.cursor()

    # -------------------------------------
    # CREATE TABLE
    # -------------------------------------
    cur.execute("""
        CREATE TABLE IF NOT EXISTS shipments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tracking_number TEXT UNIQUE NOT NULL,
            origin TEXT NOT NULL,
            destination TEXT NOT NULL,
            customer_name TEXT,
            status TEXT NOT NULL,
            shipped_at TEXT NOT NULL,      -- YYYY-MM-DD
            delivered_at TEXT
        );
    """)

    # -------------------------------------
    # SAMPLE DATA (IGNORE IF EXISTS)
    # -------------------------------------
    sample_rows = [
        ("TRK001", "Dubai", "Adelaide", "ACME Logistics", "Delivered", "2025-10-10", "2025-10-20"),
        ("TRK002", "Singapore", "Adelaide", "Global Trade Co", "In Transit", "2025-11-01", None),
        ("TRK003", "Dubai", "London", "ACME Logistics", "Delivered", "2025-11-03", "2025-11-10")
    ]

    cur.executemany("""
        INSERT OR IGNORE INTO shipments
        (tracking_number, origin, destination, customer_name, status, shipped_at, delivered_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, sample_rows)

    conn.commit()
    conn.close()
    print("SQLite DB created & seeded successfully.")

if __name__ == "__main__":
    init_db()
