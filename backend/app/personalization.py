from .memory import VectorMemory
memory = VectorMemory()
from typing import Dict
USER_PROFILES: Dict[str, dict] = {}

def update_user_profile(user_id: str, message: str):
    emb = memory.embed(message)
    profile = USER_PROFILES.get(user_id)
    if profile is None:
        USER_PROFILES[user_id] = {"count": 1, "avg_vec": emb}
    else:
        cnt = profile["count"]
        profile["avg_vec"] = (profile["avg_vec"] * cnt + emb) / (cnt + 1)
        profile["count"] = cnt + 1

def get_profile_summary(user_id: str) -> str:
    return "User prefers concise technical answers." if user_id in USER_PROFILES else ""
