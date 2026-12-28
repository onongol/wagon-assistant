from app.db.config import DatabaseSettings
from app.db.connect import connect


def create_table(settings: DatabaseSettings) -> None:
    with connect(settings) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS answers (
                id uuid PRIMARY KEY,
                thread_id text NOT NULL,
                question text NOT NULL,
                answer text,
                model text NOT NULL,
                response_time real NOT NULL,
                input_tokens integer NOT NULL,
                output_tokens integer NOT NULL,
                model_calls integer,
                search_calls integer NOT NULL,
                citations integer NOT NULL DEFAULT 0,
                unsupported_citations integer NOT NULL DEFAULT 0,
                stop_reason text,
                relevance text,
                relevance_explanation text,
                judge_model text,
                trace_id text,
                created_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        conn.execute("""
            ALTER TABLE answers
            ADD COLUMN IF NOT EXISTS citations integer NOT NULL DEFAULT 0,
            ADD COLUMN IF NOT EXISTS unsupported_citations integer NOT NULL DEFAULT 0,
            ADD COLUMN IF NOT EXISTS judge_model text,
            ADD COLUMN IF NOT EXISTS trace_id text,
            ADD COLUMN IF NOT EXISTS model_calls integer,
            ADD COLUMN IF NOT EXISTS stop_reason text,
            ALTER COLUMN answer DROP NOT NULL
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS llm_calls (
                answer_id uuid NOT NULL REFERENCES answers (id) ON DELETE CASCADE,
                step integer NOT NULL,
                input_tokens integer,
                output_tokens integer,
                seconds real NOT NULL,
                has_tool_calls boolean,
                PRIMARY KEY (answer_id, step)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                answer_id uuid PRIMARY KEY REFERENCES answers (id) ON DELETE CASCADE,
                feedback smallint NOT NULL CHECK (feedback IN (-1, 1)),
                created_at timestamptz NOT NULL DEFAULT now()
            )
        """)
