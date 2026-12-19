"""Interactive configuration editor for Label Studio projects.

Requires: pip install requests
Environment: LSTUDIO_PT (personal access token)
Optional: LSTUDIO_URL (default: http://localhost:8080)
"""

import os
import requests

BASE_URL = os.getenv("LSTUDIO_URL", "http://localhost:8080").rstrip("/")

# Add more supported project settings here as needed.
# Supported types: int, float, str, bool. Use "min" for numeric settings.
SETTINGS = [
    {
        "field": "maximum_annotations",
        "label": "Annotations per task",
        "type": int,
        "min": 1,
    },
    # Example: {"field": "show_skip_button", "label": "Show Skip button", "type": bool},
]


def refresh_token(session, personal_token):
    """Exchange the personal token for a short-lived access token."""
    response = requests.post(
        f"{BASE_URL}/api/token/refresh/",
        json={"refresh": personal_token},
        timeout=15,
    )
    response.raise_for_status()
    session.headers["Authorization"] = f"Bearer {response.json()['access']}"


def api(session, personal_token, method, path, **kwargs):
    """Call the API; renew the access token if it expires."""
    url = f"{BASE_URL}{path}"
    response = session.request(method, url, timeout=20, **kwargs)
    if response.status_code == 401:
        refresh_token(session, personal_token)
        response = session.request(method, url, timeout=20, **kwargs)
    response.raise_for_status()
    return response.json()


def list_projects(session, personal_token):
    """Retrieve all accessible projects, including paginated results."""
    projects = []
    page = 1
    while True:
        data = api(
            session,
            personal_token,
            "GET",
            f"/api/projects/?page={page}&page_size=100",
        )
        if isinstance(data, list):  # Compatibility with older API responses
            projects.extend(data)
            break
        projects.extend(data["results"])
        if not data.get("next"):
            break
        page += 1
    return sorted(projects, key=lambda project: project["id"])


def choose_item(number_of_items, prompt="Select number (0 to go back): "):
    """Return a zero-based menu index, or None to go back."""
    while True:
        choice = input(prompt).strip()
        if choice == "0" or choice.lower() == "q":
            return None
        if choice.isdigit() and 1 <= int(choice) <= number_of_items:
            return int(choice) - 1
        print(f"Enter a number from 1 to {number_of_items}, or 0 to go back.")


def parse_value(text, setting):
    """Convert a typed value using the setting's configuration."""
    value_type = setting["type"]
    if value_type is bool:
        choices = {"y": True, "yes": True, "true": True, "1": True,
                   "n": False, "no": False, "false": False, "0": False}
        if text.lower() not in choices:
            raise ValueError("Enter yes/no (or true/false).")
        value = choices[text.lower()]
    else:
        try:
            value = value_type(text)
        except ValueError as error:
            raise ValueError(f"Expected {value_type.__name__}.") from error
    if "min" in setting and value < setting["min"]:
        raise ValueError(f"Value must be at least {setting['min']}.")
    return value


def configure_project(session, personal_token, project_id):
    """Show the selected project's settings and allow changes."""
    path = f"/api/projects/{project_id}/"

    while True:
        project = api(session, personal_token, "GET", path)
        print(f"\nProject: {project['title']} (ID {project_id})")
        for number, setting in enumerate(SETTINGS, start=1):
            current = project.get(setting["field"], "not available")
            print(f"  {number}. {setting['label']}: {current}")
        print("  0. Back to projects")

        index = choose_item(len(SETTINGS))
        if index is None:
            return

        setting = SETTINGS[index]
        field = setting["field"]
        old_value = project.get(field)
        raw = input(f"New value for {setting['label']} (blank to cancel): ").strip()
        if not raw:
            continue
        try:
            new_value = parse_value(raw, setting)
        except ValueError as error:
            print(f"Invalid value: {error}")
            continue

        if old_value == new_value:
            print("No change needed.")
            continue

        confirm = input(f"Change {setting['label']} from {old_value} to {new_value}? [y/N] ")
        if confirm.strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            continue

        try:
            api(session, personal_token, "PATCH", path, json={field: new_value})
            updated = api(session, personal_token, "GET", path)
        except requests.RequestException as error:
            print(f"Could not update project: {error}")
            if error.response is not None:
                print(error.response.text[:400])
            continue

        actual = updated.get(field)
        if actual == new_value:
            print(f"Updated: {setting['label']} = {actual}")
        else:
            print(f"Warning: server reports {field} = {actual} (expected {new_value}).")


def main():
    personal_token = os.getenv("LSTUDIO_PT")
    if not personal_token:
        raise SystemExit("Set the LSTUDIO_PT environment variable first.")

    with requests.Session() as session:
        refresh_token(session, personal_token)
        while True:
            projects = list_projects(session, personal_token)
            print(f"\nLabel Studio — {len(projects)} project(s) at {BASE_URL}")
            if not projects:
                print("No projects found.")
                return
            for number, project in enumerate(projects, start=1):
                print(f"  {number}. {project['title']} (ID {project['id']})")
            print("  0. Exit")

            index = choose_item(len(projects))
            if index is None:
                return
            configure_project(session, personal_token, projects[index]["id"])


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")
    except requests.RequestException as error:
        print(f"\nLabel Studio connection error: {error}")
        if error.response is not None:
            print(error.response.text[:400])
        raise SystemExit(1)
