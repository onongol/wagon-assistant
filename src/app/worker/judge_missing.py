from app.db.config import get_database_settings
from app.monitoring.db.load import unjudged_answer_ids
from app.worker.enqueue import enqueue_judge


def main() -> None:
    answer_ids = unjudged_answer_ids(get_database_settings())
    for answer_id in answer_ids:
        enqueue_judge(answer_id)
    print(f"Queued {len(answer_ids)} answers for the judge")


if __name__ == "__main__":
    main()
