import asyncio
import re
from collections import defaultdict, deque
from time import monotonic

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

COOKIE = "voicebot_session"


class Login(BaseModel):
    model_config = ConfigDict(strict=True)
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9._-]+$")
    password: str = Field(min_length=8, max_length=128)
    remember: bool = False


class Register(Login):
    name: str = Field(min_length=1, max_length=60)


def routes(app, secure):
    hasher = PasswordHasher()
    slots = asyncio.Semaphore(2)
    attempts = defaultdict(deque)

    def limit(req):
        now = monotonic()
        if len(attempts) > 4096:
            for k in list(attempts):
                if not attempts[k] or attempts[k][-1] < now - 60:
                    del attempts[k]
        ip = req.client.host
        bucket = attempts[ip]
        while bucket and bucket[0] < now - 60:
            bucket.popleft()
        if len(bucket) >= 20:
            raise HTTPException(429, "Thử lại sau một phút.")
        bucket.append(now)

    def current(req: Request):
        user = app.state.store.identify(req.cookies.get(COOKIE))
        if req.headers.get("x-owner", user["id"]) != user["id"]:
            raise HTTPException(401, "Tài khoản đã thay đổi.")
        return user

    def grant(req, res, uid, remember=False, demo=False):
        db = app.state.store
        old = req.cookies.get(COOKIE)
        ttl = 3600 if demo else (7 * 86400 if remember else 8 * 3600)
        token, expires = db.issue(uid, ttl)
        if old:
            db.revoke(old)
        res.set_cookie(
            COOKIE,
            token,
            httponly=True,
            secure=secure or req.url.scheme == "https",
            samesite="strict",
            max_age=ttl if remember else None,
        )
        return {"success": True, "user": db.identify(token)}

    @app.post("/api/auth/register")
    async def register(req: Request, res: Response, form: Register):
        limit(req)
        if not form.name.strip() or not form.password.strip() or re.search(r"[\x00-\x1f]", form.name):
            raise HTTPException(422, "Kiểm tra tên và mật khẩu.")
        async with slots:
            hashed = await asyncio.to_thread(hasher.hash, form.password)
        uid = app.state.store.create(form.username.lower(), hashed, form.name.strip())
        return grant(req, res, uid, form.remember)

    @app.post("/api/auth/login")
    async def login(req: Request, res: Response, form: Login):
        limit(req)
        row = app.state.store.account(form.username.lower())
        try:
            async with slots:
                if row and await asyncio.to_thread(hasher.verify, row["password"], form.password):
                    return grant(req, res, row["id"], form.remember)
        except VerificationError:
            pass
        raise HTTPException(401, "Tên đăng nhập hoặc mật khẩu chưa đúng.")

    @app.post("/api/auth/demo")
    async def guest(req: Request, res: Response):
        limit(req)
        return grant(req, res, app.state.store.create(), demo=True)

    @app.get("/api/auth/me")
    async def me(req: Request):
        return {"success": True, "user": current(req)}

    @app.get("/api/settings")
    async def defaults(req: Request):
        current(req)
        return app.state.settings.model_dump()

    @app.post("/api/auth/logout")
    async def logout(req: Request, res: Response):
        if req.headers.get("x-owner"):
            current(req)
        app.state.store.revoke(req.cookies.get(COOKIE))
        res.delete_cookie(COOKIE, httponly=True, samesite="strict")
        return {"success": True}

    @app.get("/api/conversations")
    async def listing(req: Request):
        return app.state.store.history(current(req)["id"])

    @app.get("/api/conversations/{sid}")
    async def conversation(req: Request, sid: str):
        return app.state.store.history(current(req)["id"], sid)

    @app.post("/api/conversations")
    async def create(req: Request):
        return {"session_id": app.state.store.new_chat(current(req))}

    @app.delete("/api/conversations/{sid}")
    async def remove(req: Request, sid: str):
        app.state.store.delete(current(req)["id"], sid)
        return {"success": True}

    @app.delete("/api/conversations")
    async def remove_all(req: Request):
        app.state.store.delete(current(req)["id"])
        return {"success": True}
