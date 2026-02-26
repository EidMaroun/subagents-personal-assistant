# tools/email_tool.py
import base64
from email.mime.text import MIMEText
from langchain.tools import tool
from googleapiclient.errors import HttpError
from clients.gmail_client import get_gmail_service

@tool
def send_email(
    to: list[str],
    subject: str,
    body: str,
    cc: list[str] | None = None
) -> str:
    """
    Send an email using Gmail API.
    Requires properly formatted email addresses.
    """

    try:
        service = get_gmail_service()

        message = MIMEText(body)
        message["to"] = ", ".join(to)
        message["subject"] = subject

        if cc:
            message["cc"] = ", ".join(cc)

        raw_message = base64.urlsafe_b64encode(
            message.as_bytes()
        ).decode()

        send_body = {
            "raw": raw_message
        }

        service.users().messages().send(
            userId="me",
            body=send_body
        ).execute()
        return f"Email sent to {', '.join(to)} - Subject: {subject}"
    except HttpError as e:
        return f"Gmail API error: {e}. Re-authenticate with Gmail send scope."
    except Exception as e:  # noqa: BLE001
        return f"Failed to send email (auth/network issue likely): {e}"
