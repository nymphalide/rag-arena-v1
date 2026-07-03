from typing import AsyncGenerator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    container = request.app.container
    session_factory = await container.pg_session_factory()
    async with session_factory.begin() as session:
        yield session