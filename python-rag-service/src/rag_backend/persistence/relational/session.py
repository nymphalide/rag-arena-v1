from sqlalchemy.orm import declarative_base

# The database connections are now managed by the DI Container.
# This file only holds the Base class required by SQLAlchemy models.

Base = declarative_base()