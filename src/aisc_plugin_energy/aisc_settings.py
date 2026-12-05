"""Project settings shared by the AISC plugins: their definitions, reading them safely, and the monitoring export.

A project sets these once and every plugin of this package uses them: country, carbon intensity, PUE, CPU
power, Electricity Maps, and the monitoring endpoint.
"""

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from aisc_plugin_interface import ConfigCategory, ConfigValueType, project_config

from .contract import valid_zone

if TYPE_CHECKING:
    from energy_footprint.core.result import EvaluationOutput

DEFAULT_COUNTRY = "LUX"

COUNTRY_SETTING = "energy_country_iso_code"
REGION_SETTING = "energy_region"
INTENSITY_SETTING = "energy_carbon_intensity_g_per_kwh"
PUE_SETTING = "energy_pue"
CPU_POWER_SETTING = "energy_cpu_power_watts"
ZONE_SETTING = "electricity_maps_zone"
TOKEN_SECRET = "electricity_maps_api_token"
MONITORING_URL_SETTING = "monitoring_endpoint_url"
MONITORING_KEY_SECRET = "monitoring_api_key"
PACKAGE_NAME = "energy-footprint"
# CodeCarbon regions are names such as "california" or "quebec"
REGION_PATTERN = re.compile(r"^[A-Za-z][A-Za-z _-]{0,40}$")

# Labels are all AISC shows next to each project setting dropdown, so they say what to create.
# AISC lists the definitions bottom-up: the most common settings are at the bottom.
# (key, label, category, value type), applied bottom-up like a decorator stack
_DEFINITIONS = [
    (
        MONITORING_KEY_SECRET,
        "Monitoring API key (sent as X-Api-Key): optional, a Secret",
        ConfigCategory.SECRETS,
        ConfigValueType.STRING,
    ),
    (
        MONITORING_URL_SETTING,
        "Monitoring endpoint URL for the results: optional, a String such as http://host:8088/v1/sandbox-results",
        ConfigCategory.VARIABLES,
        ConfigValueType.STRING,
    ),
    (
        TOKEN_SECRET,
        "Electricity Maps API token for live intensity: optional, a Secret",
        ConfigCategory.SECRETS,
        ConfigValueType.STRING,
    ),
    (
        ZONE_SETTING,
        "Electricity Maps zone for live intensity: optional, a String such as GR",
        ConfigCategory.VARIABLES,
        ConfigValueType.STRING,
    ),
    (
        REGION_SETTING,
        "Region within the country (USA, Canada, Nordics only): optional, a String",
        ConfigCategory.VARIABLES,
        ConfigValueType.STRING,
    ),
    (
        CPU_POWER_SETTING,
        "CPU power in watts, improves estimates without hardware meters: optional, a Number",
        ConfigCategory.VARIABLES,
        ConfigValueType.NUMBER,
    ),
    (
        PUE_SETTING,
        "Data-centre PUE (default 1.0): optional, a Number such as 1.4",
        ConfigCategory.VARIABLES,
        ConfigValueType.NUMBER,
    ),
    (
        INTENSITY_SETTING,
        "Grid carbon intensity in gCO2eq/kWh: optional, a Number",
        ConfigCategory.VARIABLES,
        ConfigValueType.NUMBER,
    ),
    (
        COUNTRY_SETTING,
        "Country for carbon intensity (default LUX): optional, a String such as GRC",
        ConfigCategory.VARIABLES,
        ConfigValueType.STRING,
    ),
]


def project_settings(cls: type) -> type:
    """Class decorator: the shared project settings, in the same order as the stacked decorators they replace."""
    for key, label, category, value_type in reversed(_DEFINITIONS):
        cls = project_config(key, label, category, value_type, required=False)(cls)
    return cls


def shown(value: object) -> str:
    """A setting's value, shortened for a note in the report."""
    text = str(value)
    return text if len(text) <= 60 else text[:57] + "..."


class ProjectSettingsMixin:
    """Reading the shared project settings, for a BaseEvaluationPlugin subclass."""

    def _checked_settings(
        self, other_secrets: dict[str, str | None] | None = None
    ) -> tuple[str | None, str | None, str | None, str | None, list[str]]:
        """Country, region, Electricity Maps zone and token from the project, with impossible values dropped.

        A project setting dropdown can point at any value of the right type, e.g. the monitoring URL picked as
        the country. Such values are ignored with a note in the report, and a secret is never sent to a service
        it wasn't meant for. `other_secrets`: further secrets (label -> value) the token must not equal.
        """
        notes = []

        country = (self.get_project_setting(COUNTRY_SETTING) or "").strip() or None
        if country is not None and not (len(country) == 3 and country.isalpha()):
            notes.append(f"Country '{shown(country)}' is not a 3-letter country code; {DEFAULT_COUNTRY} was used.")
            country = None
        region = (self.get_project_setting(REGION_SETTING) or "").strip() or None
        if region is not None and not REGION_PATTERN.match(region):
            notes.append(f"Region '{shown(region)}' is not a region name; no region was used.")
            region = None
        zone = (self.get_project_setting(ZONE_SETTING) or "").strip() or None
        token = self.get_secret(TOKEN_SECRET)
        if zone is not None and not valid_zone(zone):
            notes.append(
                f"Electricity Maps zone '{shown(zone)}' is not a zone code (e.g. GR); "
                "no live lookup was made and the token was not sent."
            )
            zone = None
        protected = {"the monitoring API key": self.get_secret(MONITORING_KEY_SECRET), **(other_secrets or {})}
        for label, secret in protected.items():
            if token and secret and token == secret:
                notes.append(
                    f"The Electricity Maps token is the same secret as {label}, so it was not sent to "
                    "Electricity Maps. Check which secret each project setting points to."
                )
                token = None
        for note in notes:
            self.logger.warning("Setting ignored: %s", note)
        return country, region, zone, token, notes

    def _number_setting(self, key: str) -> float | None:
        value = self.get_project_setting(key)
        if value in (None, ""):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            self.logger.warning("Project setting '%s' is not a number: %r", key, value)
            return None

    def _send_to_monitoring(
        self,
        output: "EvaluationOutput",
        *,
        enabled: bool,
        model: Callable[[], str],
        dataset: Callable[[], str],
        other_secrets: dict[str, str | None] | None = None,
    ) -> None:
        """Send one event per variant to the project's monitoring endpoint, if one is set. Never fails the run.

        `model` and `dataset` give the names used in the events; they are only called when something is sent.
        `other_secrets` (label -> value): secrets meant for other services; when the monitoring key equals one,
        nothing is sent, so that secret never reaches the monitoring system.
        """
        url = (self.get_project_setting(MONITORING_URL_SETTING) or "").strip()
        if not enabled or not url:
            return
        if not url.startswith(("http://", "https://")):
            output.notes.append(f"Monitoring endpoint '{url[:60]}' is not an http(s) URL; nothing was sent.")
            return
        api_key = self.get_secret(MONITORING_KEY_SECRET)
        for label, secret in (other_secrets or {}).items():
            if api_key and secret and api_key == secret:
                output.notes.append(
                    f"The monitoring API key is the same secret as {label}, so nothing was sent to the monitoring "
                    "endpoint. Check which secret each project setting points to."
                )
                self.logger.warning("Monitoring export skipped: its API key is the same secret as %s", label)
                return
        import uuid
        from importlib.metadata import PackageNotFoundError, version

        from energy_footprint.core.export import build_events, send_events

        try:
            plugin_version = version(PACKAGE_NAME)
        except PackageNotFoundError:
            plugin_version = "unknown"
        run_id = str(uuid.uuid4())
        events = build_events(output, run_id=run_id, model=model(), dataset=dataset(), version=plugin_version)
        result = send_events(events, url, api_key)
        if result.failed:
            output.export_note = (
                f"{result.failed} of {len(events)} events could not be sent to {url} ({result.first_error}); "
                f"the results here are complete. Run ID {run_id}."
            )
        else:
            output.export_note = f"sent {result.sent} events to {url}, one per variant. Run ID {run_id}."
        # What was sent and what happened, for audit; the API key is never part of it
        record: dict[str, Any] = {
            "url": url,
            "run_id": run_id,
            "sent": result.sent,
            "failed": result.failed,
            "results": result.results,
            "events": events,
        }
        self.upload_artifact("monitoring_export.json", json.dumps(record, indent=2).encode())
