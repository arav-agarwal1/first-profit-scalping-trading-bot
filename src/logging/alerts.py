"""
Discord webhook alerts. Step 7 adds rate-limiting and batching;
this module provides the core send primitive used by the live runner.
"""

import httpx
from loguru import logger

_MAX_MESSAGE_LEN = 1900  # Discord hard limit is 2000; leave headroom


async def send_discord(webhook_url: str, message: str) -> None:
    """POST a message to the Discord webhook. Silently skips if URL is unset.

    Truncates messages that exceed Discord's 2000-character limit.
    Logs a warning on failure rather than raising — alert delivery is
    best-effort; a failed webhook must never crash the trading loop.
    """
    if not webhook_url:
        logger.debug("Discord webhook URL not configured, skipping alert")
        return

    payload_message = message[:_MAX_MESSAGE_LEN]
    if len(message) > _MAX_MESSAGE_LEN:
        payload_message = payload_message + " …[truncated]"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                webhook_url,
                json={"content": payload_message},
            )
            response.raise_for_status()
    except Exception as exc:
        logger.warning(f"Discord alert failed (non-fatal): {exc}")
