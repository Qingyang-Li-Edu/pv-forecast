"""Raw data ingestion: parse site-specific formats into standardised CSVs."""

from solar_power_forecast.data.ingest.hangyan_pv import ingest_hangyan_pv
from solar_power_forecast.data.ingest.stanford_pv import ingest_stanford_pv
from solar_power_forecast.data.ingest.weather_labels import generate_weather_labels

__all__ = [
    "ingest_hangyan_pv",
    "ingest_stanford_pv",
    "generate_weather_labels",
]
