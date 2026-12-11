import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is required. Set it in .env; SQLite must be configured explicitly.")

connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False
elif DATABASE_URL.startswith("mysql+pymysql://"):
    connect_args["connect_timeout"] = 5

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def initialize_database():
    try:
        with engine.connect() as connection:
            if engine.dialect.name == "mysql":
                selected_database = connection.exec_driver_sql("SELECT DATABASE()").scalar_one_or_none()
                if selected_database != "stockpilot":
                    raise RuntimeError(
                        f"DATABASE_URL must select the 'stockpilot' database; selected {selected_database!r}."
                    )
            Base.metadata.create_all(bind=connection)
    except OperationalError as exc:
        code = exc.orig.args[0] if getattr(exc.orig, "args", None) else None
        if code == 1045:
            detail = "MySQL rejected the username or password. Check DATABASE_URL credentials."
        elif code == 1049:
            detail = "The MySQL database does not exist. Create 'stockpilot' before starting the backend."
        elif code in {2002, 2003, 2006, 2013} or "timed out" in str(exc.orig).lower():
            detail = "MySQL is unavailable or the connection timed out. Check that the server is running and reachable."
        else:
            detail = "Check DATABASE_URL and database availability."
        raise RuntimeError(f"Database initialization failed: {detail}") from exc

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
