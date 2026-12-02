"""Signing boundary for Google AI Ultra's DPoP-bound refresh grants.

PKCE authenticates the authorization-code exchange, not subsequent requests
with a sender-constrained refresh token. The credential owner will create
one key per grant and use it to sign proofs at the OAuth token endpoint.
Until a signer is supplied, neither operation can produce usable material.
"""


class SigningUnavailable(RuntimeError):
    pass


def create_key() -> str:
    """Return an opaque private key reference suitable for the protected grant store."""
    raise SigningUnavailable("Google AI Ultra sign-in is not available yet")


def sign_dpop(key: str, claims: dict) -> str:
    """Sign a compact ES256 JWT with typ dpop+jwt and a public-only P-256 JWK."""
    raise SigningUnavailable("Google AI Ultra token refresh is not available yet")
