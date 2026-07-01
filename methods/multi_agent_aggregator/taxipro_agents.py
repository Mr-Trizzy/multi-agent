"""Persona prompts and label utilities for TAXI-PRO agent experiments."""

from __future__ import annotations

TYPE_LABELS = {
    0: "lower_pickup",
    1: "lower_dropoff",
    2: "midtown_pickup",
    3: "midtown_dropoff",
    4: "upper_pickup",
    5: "upper_dropoff",
}

LABEL_TO_TYPE = {v: k for k, v in TYPE_LABELS.items()}

AGENTS = [
    {
        "id": "transition_modeler",
        "name": "Transition Modeler",
        "persona": "You focus on event-type transitions and pickup/dropoff alternation patterns.",
    },
    {
        "id": "spatial_mapper",
        "name": "Spatial Mapper",
        "persona": "You focus on Manhattan geography, map patches, and movement between lower, midtown, and upper areas.",
    },
    {
        "id": "temporal_regularist",
        "name": "Temporal Regularist",
        "persona": "You focus on recent time intervals and the rhythm of the driver's event sequence.",
    },
    {
        "id": "trip_flow_analyst",
        "name": "Trip Flow Analyst",
        "persona": "You focus on trip flow: pickup origins, dropoff destinations, passenger count, and distance.",
    },
    {
        "id": "local_area_specialist",
        "name": "Local Area Specialist",
        "persona": "You focus on named neighborhoods and local area continuity in the text descriptions.",
    },
    {
        "id": "map_visual_reader",
        "name": "Map Visual Reader",
        "persona": "You focus on visual map evidence from the provided map patches.",
    },
    {
        "id": "driver_habit_modeler",
        "name": "Driver Habit Modeler",
        "persona": "You focus on driver-specific repeated habits and recent route preferences.",
    },
    {
        "id": "balanced_forecaster",
        "name": "Balanced Forecaster",
        "persona": "You combine temporal, spatial, textual, and visual evidence conservatively.",
    },
]
