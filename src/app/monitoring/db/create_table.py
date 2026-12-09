from app.db.config import DatabaseSettings
from app.db.connect import connect


def create_table(settings: DatabaseSettings) -> None:
    with connect(settings) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS answers (
                id uuid PRIMARY KEY,
                thread_id text NOT NULL,
                question text NOT NULL,
                answer text NOT NULL,
                model text NOT NULL,
                response_time real NOT NULL,
                input_tokens integer NOT NULL,
                output_tokens integer NOT NULL,
                search_calls integer NOT NULL,
                relevance text,
                relevance_explanation text,
                created_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                answer_id uuid PRIMARY KEY REFERENCES answers (id) ON DELETE CASCADE,
                feedback smallint NOT NULL CHECK (feedback IN (-1, 1)),
                created_at timestamptz NOT NULL DEFAULT now()
            )
        """)
