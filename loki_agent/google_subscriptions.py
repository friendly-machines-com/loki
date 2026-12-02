"""Build-time settings for Loki's own Google AI Ultra registration.

The API-key Gemini service does not spend the subscriber's quota. The CLI,
model picker and broker share these settings so no catalog or saved session
can supply a registration or choose where to send a quota bearer token.
The route and scope are from Pi PR #12614; confirm them with Google at approval.
"""

PROVIDER_ID = "google-ai-ultra"
PROVIDER_NAME = "Google AI Ultra"
PROTOCOL = "google_interactions"
QUOTA_URL = "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota"
QUOTA_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"

ISSUER = "https://accounts.google.com"
AUTHORIZE_URL = f"{ISSUER}/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
CALLBACK_PATH = "/oauth2callback"

# Populate only from Loki's approved Desktop registration and plan catalog.
# Desktop client identifiers (and any installed-app registration secret) are
# not user credentials. Do not copy another application's registration.
OAUTH_CLIENT_ID: str | None = None
OAUTH_CLIENT_SECRET: str | None = None
MODEL_NAMES: dict[str, str] = {}  # approved model ID -> display name
