# from sqlalchemy.orm import Session

# from config.models import User


# def get_user_by_email(email: str, db: Session) -> User | None:
#     return db.query(User).filter(User.email == email, User.deleted_at == None).first()


# import whisper

# model = whisper.load_model("large-v3")  # or "medium", "base", etc.
