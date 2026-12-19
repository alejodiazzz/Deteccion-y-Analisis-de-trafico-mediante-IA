"""Spanish labels for what end users read (PDF, dashboard). Code and data files stay in English."""
from vtia.domain.classes import RoadClass

CLASS = {
    RoadClass.PEDESTRIAN: "Peatón",
    RoadClass.BICYCLE: "Bicicleta",
    RoadClass.MOTORCYCLE: "Motocicleta",
    RoadClass.CAR: "Automóvil",
    RoadClass.BUS: "Bus",
    RoadClass.TRUCK: "Camión",
}

BACKGROUND_LABEL = "Falso positivo"  # confusion matrix: a detection that matches no object
MISSED_LABEL = "No detectado"        # confusion matrix: an object no detection matched

ALERT = {
    "wrong_way": "Contraflujo",
    "restricted_hours": "Horario restringido",
    "forbidden_in_zone": "Clase no permitida en zona",
    "long_dwell": "Permanencia prolongada",
    "crowding": "Aglomeración",
    "lane_weaving": "Zigzagueo / invasión de carril",
    "stationary": "Detención atípica",
    "collision": "Posible colisión",
}


def duration(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s" if m else f"{s} s"
