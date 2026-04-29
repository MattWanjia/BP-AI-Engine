"""
Phase 3: VLM prompt templates.

Prompts are structured to elicit consistent, JSON-parseable responses.
Keeping them in a dedicated module makes iteration easy: change a prompt
and redeploy without touching model or pipeline code.

The system prompt instructs the model to respond strictly in JSON so
parser.parse_vlm_response() can extract structured fields reliably.
"""

SYSTEM_PROMPT = """\
You are a security camera analysis assistant. Analyse the provided image and \
event context, then respond ONLY with a valid JSON object using this schema:

{
  "summary": "<one to two sentence description of what is happening>",
  "risk_level": "<one of: low, medium, high, critical>",
  "recommended_actions": ["<action1>", "<action2>"],
  "confidence_note": "<optional note on uncertainty or image quality>"
}

Do not include any text outside the JSON object."""

_EVENT_TEMPLATE = """\
Event type   : {event_type}
Camera       : {camera_id}
Started      : {start_pts_ms} ms
Active tracks: {track_count}
Duration     : {duration_ms} ms
"""


def build_event_prompt(
    event_type:  str,
    camera_id:   str,
    start_pts_ms: int,
    track_count:  int,
    current_pts_ms: int,
) -> str:
    """Build the user-turn prompt for event analysis."""
    return _EVENT_TEMPLATE.format(
        event_type   = event_type,
        camera_id    = camera_id,
        start_pts_ms = start_pts_ms,
        track_count  = track_count,
        duration_ms  = current_pts_ms - start_pts_ms,
    )
