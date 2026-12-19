"""Road conflict settings and results for the metric dashboard."""

import io
import json
from math import dist
import pandas as pd
import streamlit as st
from vtia.domain.road_risk import evaluate, settings, UNITS

LABELS = {
    "ttc": "TTC estimado",
    "pet": "PET observado",
    "braking": "Frenada intensa",
    "following": "Distancia de seguimiento",
    "speeding": "Exceso de velocidad",
}


def controls(plane, key, editor, image, w, h):
    cfg = settings(plane.config.get("risk", {}), plane)
    with st.expander("Configurar los cinco indicadores de riesgo"):
        st.caption(
            "Umbrales experimentales para revisión. No determinan infracciones. Cada perfil corresponde a un encuadre, un carril recto y una zona de cruce."
        )

        def number(label, k, default):
            return st.number_input(
                label,
                min_value=0.01,
                value=float(default) if default is not None else None,
                step=0.1,
                key=key + k,
            )

        cfg["limit_kmh"] = number(
            "Límite de la vía (km/h), si se conoce", "limit", cfg["limit_kmh"]
        )
        for k, label in [
            ("contact_m", "Separación de contacto estimada (m)"),
            ("horizon_s", "Horizonte del TTC (s)"),
            ("ttc_s", "TTC máximo para marcar (s)"),
            ("pet_s", "PET máximo para marcar (s)"),
            ("brake_m_s2", "Desaceleración para posible frenada de emergencia (m/s²)"),
            ("headway_s", "Intervalo mínimo de seguimiento (s)"),
        ]:
            cfg[k] = number(label, k, cfg[k])
        for k, label, help_text in [
            (
                "lane",
                "Definir carril de seguimiento",
                "Dibuja una línea por el centro del carril, desde el inicio hacia el final en el sentido de circulación.",
            ),
            (
                "zone",
                "Definir zona de conflicto para PET",
                "Dibuja una línea desde el centro del cruce hasta el borde de la zona circular de conflicto. El círculo debe quedar dentro de la calibración.",
            ),
        ]:
            if cfg[k]:
                st.write(
                    "Carril cargado" if k == "lane" else "Zona de conflicto cargada",
                    cfg[k],
                )
                if st.checkbox(
                    "Conservar "
                    + ("carril" if k == "lane" else "zona")
                    + " del archivo",
                    True,
                    key=key + k + "keep",
                ):
                    continue
            cfg[k] = None
            if not st.checkbox(label, key=key + k + "enable"):
                continue
            st.info(help_text)
            result = editor(
                key=key + k + "draw",
                data={"image": image, "w": w, "h": h, "shapes": [], "labels": {}},
                default={"shapes": []},
                on_shapes_change=lambda: None,
            )
            lines = result.shapes or []
            if len(lines) != 1 or lines[0]["kind"] != "line":
                st.warning(
                    "Falta una línea válida. Este indicador seguirá desactivado."
                )
                continue
            a, b = [plane.project(*pt) for pt in lines[0]["pts"]]
            if a is None or b is None:
                st.warning("Ambos extremos deben estar dentro del perímetro calibrado.")
                continue
            if k == "lane":
                width = number("Ancho medido del carril (m)", "width", None)
                if width:
                    cfg[k] = dict(start=list(a), end=list(b), width_m=width)
            else:
                cfg[k] = dict(center=list(a), radius_m=dist(a, b))
                st.caption(f"Radio de conflicto estimado {dist(a, b):.2f} m")
        plane.config["risk"] = settings(cfg, plane)


@st.cache_data(show_spinner=False, max_entries=2)
def risk_data(positions, cfg, hz):
    output = io.StringIO()
    stats = evaluate(io.StringIO(positions), output, cfg, hz)
    return stats, output.getvalue()


def results(video, plane, positions, hz):
    cfg = settings(plane.config.get("risk", {}), plane)
    stats, raw = risk_data(positions, cfg, hz)
    st.subheader("Indicadores de riesgo vial")
    st.caption(
        "Mínimos para TTC, PET y seguimiento. Máximos para desaceleración y exceso. Los episodios agrupan marcas consecutivas, sin envío de alertas."
    )
    missing = {
        "pet": ("zone", "Falta zona de cruce"),
        "following": ("lane", "Falta carril"),
        "speeding": ("limit_kmh", "Falta límite"),
    }
    rows = []
    for k, r in stats.items():
        metric = (
            "Sin medición" if r["extreme"] is None else f"{r['extreme']:.2f} {UNITS[k]}"
        )
        if k in missing and not cfg[missing[k][0]]:
            metric = missing[k][1]
        rows.append(
            {
                "Indicador": LABELS[k],
                "Extremo observado": metric,
                "Muestras": r["samples"],
                "Episodios": r["episodes"] if r["samples"] else None,
            }
        )
    st.dataframe(rows, hide_index=True)
    if any(r["flags"] for r in stats.values()):
        df = pd.read_csv(io.StringIO(raw))
        marked = df[df.episode_start == 1].sort_values("seconds").copy()
        marked["indicator"] = marked.indicator.map(LABELS)
        st.write("Inicio de episodios para revisión")
        st.dataframe(
            marked[
                ["seconds", "indicator", "id_a", "id_b", "value", "unit", "headway_s"]
            ].rename(
                columns={
                    "seconds": "Segundo",
                    "indicator": "Indicador",
                    "id_a": "ID A",
                    "id_b": "ID B",
                    "value": "Valor",
                    "unit": "Unidad",
                    "headway_s": "Intervalo (s)",
                }
            ),
            hide_index=True,
        )
    st.download_button(
        "Descargar indicadores", raw, video.stem + ".risk.csv", "text/csv"
    )
    st.download_button(
        "Descargar resumen y umbrales",
        json.dumps(dict(settings=cfg, indicators=stats), indent=2),
        video.stem + ".risk.json",
        "application/json",
    )
