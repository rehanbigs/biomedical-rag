"""Stage 9a: authentication and authorisation with OAuth2 + JWT bearer tokens.

The vocabulary (interviewers check you keep these apart)
--------------------------------------------------------
* AUTHENTICATION = who are you?    (username + password -> token)
* AUTHORISATION  = what may you do? (scopes inside the token)
* OAuth2 is an AUTHORISATION framework: it defines how a client obtains an
  access token and presents it ("Authorization: Bearer <token>").
* JWT (JSON Web Token) is a token FORMAT: header.payload.signature, base64url.
  The payload (claims) is readable by anyone; the SIGNATURE (HMAC-SHA256 with
  our secret) makes it tamper-proof. Never put secrets in a JWT.

The flow in this API
--------------------
  1. POST /token  (form: username, password)
     -> verify the password hash -> issue a signed JWT, valid 30 minutes:
        {"sub": "researcher", "scopes": ["ask"], "exp": ..., "iat": ...,
         "jti": "<unique id>", "iss": "biomedical-rag", "aud": "biomedical-rag-api"}
  2. Every request: "Authorization: Bearer <jwt>"
     -> verify signature, expiry, issuer, audience -> check the endpoint's
        required scopes. Missing/invalid token gives 401; valid token without
        the scope gives 403.
  3. POST /logout -> the token's jti goes on a revocation list. JWTs are
     STATELESS (the server doesn't store them), so you can't "delete" one;
     a denylist checked on each request, plus short expiry, is the standard fix.

Production reality (say this in the interview)
----------------------------------------------
We play two roles here: the AUTHORISATION SERVER (/token issues tokens) and
the RESOURCE SERVER (the API validates them). In production you'd delegate the
first to an identity provider (Auth0, Okta, Keycloak, Google, Entra ID) using
the Authorization Code flow with PKCE for user-facing apps, or Client
Credentials for service-to-service. The API would then only validate the
provider's tokens, usually RS256-signed and checked against its public JWKS
keys. The password grant used here is fine for a demo, but OAuth 2.1
deprecates it, because the client sees the user's password.

Password storage: never store plaintext or a fast hash (sha256). We use
PBKDF2-HMAC-SHA256 with a random salt and 200k iterations (deliberately slow,
which makes brute force expensive), and hmac.compare_digest for a
constant-time comparison that leaks nothing through timing.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
import uuid
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, SecurityScopes

from config import JWT_SECRET, JWT_ALGORITHM, ACCESS_TOKEN_MINUTES

ISSUER = "biomedical-rag"
AUDIENCE = "biomedical-rag-api"
SCOPES = {"ask": "Ask questions of the RAG system", "admin": "View metrics and manage caches"}
PBKDF2_ITERATIONS = 200_000

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token", scopes=SCOPES)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    _, iterations, salt_hex, digest_hex = stored.split("$")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations))
    return hmac.compare_digest(digest.hex(), digest_hex)


@dataclass
class User:
    username: str
    scopes: list[str]
    password_hash: str = ""


# Demo user store. Passwords come from the environment and are hashed at
# startup, so plaintext never sits in a data structure. In production this is
# a database table, or the identity provider's job.
USERS = {
    "researcher": User("researcher", ["ask"], hash_password(os.getenv("DEMO_PASSWORD", "researcher-pass"))),
    "admin": User("admin", ["ask", "admin"], hash_password(os.getenv("ADMIN_PASSWORD", "admin-pass"))),
}
_DUMMY_HASH = hash_password("not-a-real-password")
REVOKED_JTIS: dict[str, float] = {}      # jti -> expiry time (so the list can be pruned)


def authenticate(username: str, password: str) -> User | None:
    user = USERS.get(username)
    # Verify against a dummy hash for unknown users, so the response time
    # doesn't reveal which usernames exist (user-enumeration timing attack).
    ok = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    return user if (user and ok) else None


def create_access_token(user: User, requested_scopes: list[str] | None = None) -> str:
    # A client may ask for fewer scopes than the user has (least privilege), never more.
    scopes = [s for s in (requested_scopes or user.scopes) if s in user.scopes]
    now = int(time.time())
    claims = {"sub": user.username, "scopes": scopes, "iat": now, "exp": now + ACCESS_TOKEN_MINUTES * 60,
              "jti": uuid.uuid4().hex, "iss": ISSUER, "aud": AUDIENCE}
    return jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict:
    # algorithms=[...] is an allow-list: it blocks the classic "alg: none" attack
    # and algorithm-confusion attacks. require= rejects tokens missing claims.
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM], audience=AUDIENCE, issuer=ISSUER,
                      options={"require": ["exp", "iat", "sub", "jti"]})


def revoke(claims: dict):
    now = time.time()
    for jti, exp in list(REVOKED_JTIS.items()):     # prune expired entries: they're dead anyway
        if exp < now:
            del REVOKED_JTIS[jti]
    REVOKED_JTIS[claims["jti"]] = claims["exp"]


def get_current_claims(security_scopes: SecurityScopes, token: str = Depends(oauth2_scheme)) -> dict:
    """FastAPI dependency. Use as Security(get_current_claims, scopes=["ask"])."""
    authenticate_header = f'Bearer scope="{security_scopes.scope_str}"' if security_scopes.scopes else "Bearer"
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                                 headers={"WWW-Authenticate": authenticate_header})
    try:
        claims = decode_token(token)
    except jwt.PyJWTError:
        raise unauthorized
    if claims["jti"] in REVOKED_JTIS or claims["sub"] not in USERS:
        raise unauthorized
    missing = [s for s in security_scopes.scopes if s not in claims.get("scopes", [])]
    if missing:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing scope(s): {', '.join(missing)}",
                            headers={"WWW-Authenticate": authenticate_header})
    return claims
