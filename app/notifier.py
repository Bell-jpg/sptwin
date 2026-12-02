"""Gmail SMTP (SSL :465) email alerts."""
from __future__ import annotations

import html
import smtplib
import ssl
from email.message import EmailMessage

from .config import settings

DIRECTION_TEXT = {
    "mutual": "Multiple matches: two or more kinds of evidence point to the same person",
    "matches_my_twin": "Describes my twin: the poster's own stats fit your Audio Twin card",
    "matches_me": "Describes me: the poster's Audio Twin card fits you",
    "same_connection": "Same 'How you're connected' card: shared artists / counts match yours",
}


class EmailNotConfigured(RuntimeError):
    pass


def send_email(to: str, subject: str, text: str, html_body: str | None = None) -> None:
    if not settings.smtp_configured:
        raise EmailNotConfigured("SMTP_USER / SMTP_APP_PASSWORD are not set in .env")
    if not to:
        raise ValueError("no recipient address")
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.SMTP_FROM
    msg["To"] = to
    msg.set_content(text)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL(settings.SMTP_HOST, settings.SMTP_PORT, context=ctx, timeout=30) as smtp:
        smtp.login(settings.SMTP_USER, settings.SMTP_APP_PASSWORD)
        smtp.send_message(msg)


def _pill_lines(pills: list[dict]) -> list[str]:
    return [f"  - {p['label']}: found '{p['found']}' vs expected '{p['expected']}'" for p in pills]


def _pill_html(pills: list[dict], color: str) -> str:
    if not pills:
        return "<em style='color:#888'>none</em>"
    return " ".join(
        f"<span style='display:inline-block;margin:2px;padding:3px 8px;border-radius:999px;"
        f"background:{color};color:#fff;font-size:12px'>{html.escape(p['label'])}: "
        f"{html.escape(p['found'])}</span>"
        for p in pills
    )


def build_match_email(match: dict, profile: dict) -> tuple[str, str, str]:
    conf = match["confidence"]
    direction = DIRECTION_TEXT.get(match["direction"], match["direction"])
    bd = match.get("breakdown") or {}
    matched, mismatched = bd.get("matched", []), bd.get("mismatched", [])
    gallery = f"{settings.PUBLIC_BASE_URL}/?match={match['id']}"
    subject = f"🎧 {conf}% Audio Twin match for {profile['name']} on {match['platform'].title()}"

    text = "\n".join(
        [
            f"Possible Spotify Wrapped 2026 Audio Twin for profile '{profile['name']}'",
            "",
            f"Confidence: {conf}%",
            f"Direction:  {direction}",
            f"Platform:   {match['platform']}  |  Author: {match.get('author') or '-'}",
            "",
            f"AI summary: {match.get('ai_summary') or '-'}",
            "",
            "Matched fields:",
            *(_pill_lines(matched) or ["  (none)"]),
            "Mismatched fields:",
            *(_pill_lines(mismatched) or ["  (none)"]),
            "",
            f"Original post: {match.get('url')}",
            f"Local gallery: {gallery}",
        ]
    )
    esc = html.escape
    body = f"""<div style="font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:620px;margin:auto;
background:#121212;color:#eee;padding:24px;border-radius:14px">
<h2 style="margin:0 0 4px;color:#1db954">{conf}% Audio Twin match</h2>
<div style="color:#aaa;margin-bottom:16px">Profile <b>{esc(profile['name'])}</b> &middot;
{esc(match['platform'].title())} &middot; {esc(match.get('author') or '')}</div>
<p style="margin:0 0 8px"><b>{esc(direction)}</b></p>
<p style="background:#1e1e1e;padding:12px;border-radius:8px">{esc(match.get('ai_summary') or '')}</p>
{f'<img src="{esc(match["image_url"])}" style="max-width:100%;border-radius:8px;margin:8px 0">' if match.get('image_url') else ''}
<p style="margin:12px 0 4px">Matched</p>{_pill_html(matched, '#15803d')}
<p style="margin:12px 0 4px">Mismatched</p>{_pill_html(mismatched, '#b91c1c')}
<p style="margin-top:20px">
<a href="{esc(match.get('url') or '#')}" style="background:#1db954;color:#000;padding:10px 16px;border-radius:999px;
text-decoration:none;font-weight:600">Open original post</a>
&nbsp;<a href="{esc(gallery)}" style="color:#1db954">Open local gallery</a></p>
</div>"""
    return subject, text, body


def send_match_alert(match: dict, profile: dict) -> None:
    subject, text, body = build_match_email(match, profile)
    send_email(profile["alert_email"], subject, text, body)


def send_test_email(to: str) -> None:
    send_email(
        to,
        "✅ Audio Twin Finder: test email",
        "Your Gmail SMTP settings work. Audio Twin match alerts will arrive like this.",
        "<div style='font-family:system-ui;padding:20px'><h2 style='color:#1db954'>It works!</h2>"
        "<p>Your Gmail SMTP settings are correct. Audio Twin match alerts will arrive at this address.</p></div>",
    )
