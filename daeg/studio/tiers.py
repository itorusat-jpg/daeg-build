import os
TIER_ORDER = {'free': 0, 'pro': 1, 'enterprise': 2}

class TierError(RuntimeError):
    pass

def resolve_tier(explicit: str | None=None) -> str:
    tier = explicit if explicit is not None else os.environ.get('DAEG_STUDIO_TIER', 'free')
    tier = tier.strip().lower()
    if tier not in TIER_ORDER:
        raise ValueError(f'Unknown tier {tier!r}; expected one of {sorted(TIER_ORDER)}')
    return tier

def require(feature: str, needed: str, current: str) -> None:
    if TIER_ORDER[current] < TIER_ORDER[needed]:
        raise TierError(f'{feature} requires the {needed!r} tier (current tier: {current!r}). Set tier={needed!r} or DAEG_STUDIO_TIER={needed}.')