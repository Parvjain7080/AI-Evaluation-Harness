from collections.abc import Iterator

import logging

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings


log = logging.getLogger("evalharness.db")


class Base(DeclarativeBase):
    pass


def make_engine(url: str) -> Engine:
    kwargs: dict = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if url in ("sqlite://", "sqlite:///:memory:"):
            # every connection must see the same in-memory database
            kwargs["poolclass"] = StaticPool
    engine = create_engine(url, **kwargs)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_conn, _record):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return engine


engine = make_engine(get_settings().database_url)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def add_missing_columns(target: Engine) -> list[str]:
    """create_all() never touches existing tables, so add any columns a newer version introduced.

    Only adds columns (as nullable, with the model's server default if it has one). Renames and
    type changes still need a real migration tool such as Alembic.
    """
    added: list[str] = []
    inspector = inspect(target)
    with target.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            existing = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {column.type.compile(dialect=target.dialect)}'
                if column.server_default is not None:
                    ddl += f" DEFAULT {column.server_default.arg}"
                conn.execute(text(ddl))
                added.append(f"{table.name}.{column.name}")
    if added:
        log.info("upgraded the database, added columns: %s", ", ".join(added))
    return added


def init_db() -> None:
    from database import models  # noqa: F401  (registers the tables on Base)
    Base.metadata.create_all(engine)
    add_missing_columns(engine)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_session_factory() -> sessionmaker:
    """Background jobs open their own sessions, so they need the factory rather than one session."""
    return SessionLocal
