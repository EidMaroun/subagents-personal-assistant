from langchain.tools import tool
from clients.calendar_client import get_calendar_service
from datetime import datetime
from googleapiclient.errors import HttpError
import pytz


@tool
def create_calendar_event(
    title: str,
    start_time: str,        # ISO format: "2026-03-01T09:00:00"
    end_time: str,          # ISO format: "2026-03-01T10:00:00"
    timezone: str,
    attendees: list[str] = None,
    location: str = ""
) -> str:
    """
    Create a Google Calendar event.
    start_time and end_time MUST be ISO format without timezone offset.
    timezone must be a valid tz string (e.g., 'America/Los_Angeles').
    """

    try:
        service = get_calendar_service()

        event_body = {
            "summary": title,
            "start": {
                "dateTime": start_time,
                "timeZone": timezone,
            },
            "end": {
                "dateTime": end_time,
                "timeZone": timezone,
            },
        }

        if location:
            event_body["location"] = location

        if attendees:
            event_body["attendees"] = [{"email": email} for email in attendees]

        service.events().insert(
            calendarId="primary",
            body=event_body
        ).execute()
        return f"Event created: {title} from {start_time} to {end_time} with {len(attendees) if attendees else 'no'} attendees"
    except HttpError as e:
        return f"Calendar API error: {e}. Re-authenticate with calendar scope."
    except Exception as e:  # noqa: BLE001
        return f"Failed to create calendar event: {e}"


@tool
def get_available_time_slots(
    start_time: str,   # ISO format
    end_time: str,     # ISO format
    timezone: str,
    calendar_ids: list[str] | None = None
) -> str:
    """
    Get busy time blocks for the given time range.
    Returns busy periods from Google Calendar.
    """
    tz = pytz.timezone(timezone)
    start_dt = tz.localize(datetime.fromisoformat(start_time))
    end_dt = tz.localize(datetime.fromisoformat(end_time))

    try:
        service = get_calendar_service()
        calendar_ids = calendar_ids or ["primary"]

        body = {
            "timeMin": start_dt.isoformat(),
            "timeMax": end_dt.isoformat(),
            "timeZone": timezone,
            "items": [{"id": cal_id} for cal_id in calendar_ids],
        }

        result = service.freebusy().query(body=body).execute()
    except HttpError as e:
        return f"Calendar API error: {e}. Re-authenticate with calendar scope."
    except Exception as e:  # noqa: BLE001
        return f"Failed to fetch availability: {e}"
    calendars = result.get("calendars", {})

    if not calendars:
        return "No calendar availability data returned."

    all_busy: list[str] = []
    for cal_id, cal_payload in calendars.items():
        busy_items = cal_payload.get("busy", [])
        for item in busy_items:
            all_busy.append(f"{cal_id}: {item.get('start')} to {item.get('end')}")

    if not all_busy:
        return "No busy times found. Fully available."

    return "Busy time slots:\n" + "\n".join(all_busy)
