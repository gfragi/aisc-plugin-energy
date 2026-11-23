"""Resolution of the grid carbon intensity used to convert energy into emissions."""

import enum
import logging
import re
from dataclasses import dataclass

ELECTRICITY_MAPS_URL = "https://api.electricitymaps.com/v3/carbon-intensity/latest"
ELECTRICITY_MAPS_TIMEOUT_S = 5.0

logger = logging.getLogger(__name__)

# Electricity Maps zone codes: a country code, optionally with sub-zones, e.g. GR, DE, US-CAL-CISO, IT-NO
ZONE_PATTERN = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{1,12}){0,3}$")


def valid_zone(zone: str | None) -> bool:
    return bool(zone) and bool(ZONE_PATTERN.match(zone.strip()))


class IntensitySource(str, enum.Enum):
    USER = "user"
    ELECTRICITY_MAPS_LIVE = "electricity-maps-live"
    COUNTRY_AVERAGE = "country-average"


@dataclass(frozen=True, slots=True)
class ResolvedIntensity:
    source: IntensitySource
    # None means CodeCarbon's bundled yearly country/region average is used
    forced_g_per_kwh: float | None = None


def fetch_live_intensity(api_token: str, zone: str, timeout: float = ELECTRICITY_MAPS_TIMEOUT_S) -> float | None:
    """Latest carbon intensity (gCO2eq/kWh) for an Electricity Maps zone, or None when unavailable."""
    import requests

    try:
        response = requests.get(
            ELECTRICITY_MAPS_URL,
            params={"zone": zone},
            headers={"auth-token": api_token},
            timeout=timeout,
        )
        response.raise_for_status()
        value = response.json().get("carbonIntensity")
    except (requests.RequestException, ValueError) as e:
        logger.warning("Electricity Maps lookup for zone '%s' failed: %s", zone, e)
        return None

    if value is None:
        logger.warning("Electricity Maps returned no carbonIntensity for zone '%s'", zone)
        return None
    return float(value)


def resolve_intensity(
    user_value: float | None,
    api_token: str | None,
    zone: str | None,
) -> ResolvedIntensity:
    """Pick the carbon intensity source: user value, then live Electricity Maps data, then country average."""
    if user_value is not None:
        return ResolvedIntensity(IntensitySource.USER, float(user_value))

    if api_token:
        if not zone:
            logger.warning("Electricity Maps token is set but no zone is configured; using country average")
        elif not valid_zone(zone):
            # Never send the token with a value that isn't a zone, e.g. a URL picked by mistake
            logger.warning(
                "Electricity Maps zone %r is not a zone code (e.g. GR, DE, US-CAL-CISO); "
                "skipping the live lookup, so the token was not sent",
                zone[:60],
            )
        else:
            live = fetch_live_intensity(api_token, zone)
            if live is not None:
                return ResolvedIntensity(IntensitySource.ELECTRICITY_MAPS_LIVE, live)

    return ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE)


def country_average_g_per_kwh(country_iso_code: str, region: str | None = None) -> float:
    """CodeCarbon's bundled yearly average for a country (or region), the value its tracker would use.

    For estimates, which have no tracker. Unknown countries get CodeCarbon's world average.
    """
    from codecarbon.core.emissions import Emissions
    from codecarbon.core.units import Energy
    from codecarbon.external.geography import GeoMetadata
    from codecarbon.input import DataSource

    geo = GeoMetadata(country_iso_code=country_iso_code.upper(), region=region)
    return Emissions(DataSource()).get_private_infra_emissions(Energy.from_energy(kWh=1), geo) * 1000
