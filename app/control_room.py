"""Dashboard tab: control room that stays quiet until an edge node sends a level 2 or 3 alert.

Subscribes to the MQTT broker (`+/+/+`), lists the alerts nobody has handled and lets the operator forward
one to police, firefighters or medical emergency services with a click (published on `<city>/<node>/despacho`).
"""
import io
import math
import struct
import wave

import streamlit as st

from vtia.adapters import labels_es as es
from vtia.application.control_room import RECIPIENTS, latest_telemetry, pending_alerts
from vtia.domain.edge_events import LEVEL_CRITICAL, dispatch_message

def _beep(hz: int, seconds: float = 0.35, rate: int = 22050) -> bytes:
    """A WAV beep. Browsers may block autoplay until the page has had a click: the visual alert is the one that counts."""
    frames = b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * hz * i / rate)))
                      for i in range(int(rate * seconds)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def _subscriber(host: str, port: int, user: str, password: str, tls: bool):
    from vtia.adapters.mqtt_bus import MqttSubscriber
    return MqttSubscriber("+/+/+", host, port, client_id="vtia-control-room",
                          username=user or None, password=password or None, tls=tls)


def _forward(host: str, port: int, auth: tuple, payload: dict, recipients: list[str], operator: str) -> None:
    from vtia.adapters.mqtt_bus import MqttPublisher
    topic, message = dispatch_message(payload, recipients, operator)
    user, password, tls = auth
    with MqttPublisher(host, port, client_id="vtia-control-room-pub",
                       username=user or None, password=password or None, tls=tls) as pub:
        pub.publish(topic, message)


def render() -> None:
    st.caption("Panel pasivo: solo muestra lo que el nodo marca como riesgo (nivel 2) o emergencia (nivel 3).")
    c1, c2, c3 = st.columns([3, 1, 2])
    host = c1.text_input("Broker MQTT", "localhost", key="cr_host")
    port = int(c2.number_input("Puerto", 1, 65535, 1883, key="cr_port"))
    operator = c3.text_input("Operador", "operador01", key="cr_operator")
    d1, d2, d3 = st.columns([2, 2, 1])
    user = d1.text_input("Usuario MQTT (opcional)", key="cr_user")
    password = d2.text_input("Contraseña MQTT", type="password", key="cr_pass")
    tls = d3.toggle("TLS", key="cr_tls", help="Cifrar la conexión (normalmente puerto 8883)")
    if not st.toggle("Conectar al broker", key="cr_on"):
        st.info("Desconectado. Active «Conectar al broker» para recibir alertas.")
        return
    try:
        sub = _subscriber(host, port, user, password, tls)
    except OSError as e:
        st.error(f"No se pudo conectar a {host}:{port}: {e}")
        return
    st.session_state.setdefault("cr_handled", set())
    st.session_state.setdefault("cr_beeped", 0)
    _live(sub, host, port, (user, password, tls), operator)


@st.fragment(run_every=2)
def _live(sub, host: str, port: int, auth: tuple, operator: str) -> None:
    if sub.error:  # an empty list from a refused connection must not read as «sin alertas»
        st.error(f"El broker rechazó la conexión: {sub.error}. Revise usuario, contraseña y TLS.")
        return
    messages = sub.snapshot()
    handled: set = st.session_state["cr_handled"]
    pending = pending_alerts(messages, handled)

    if not pending:
        st.success("Sin alertas pendientes.")
    else:
        critical = any(p.get("level") == LEVEL_CRITICAL for _, _, p in pending)
        (st.error if critical else st.warning)(f"{len(pending)} alerta(s) pendiente(s)")
        if len(pending) > st.session_state["cr_beeped"]:
            st.audio(_beep(880 if critical else 520), format="audio/wav", autoplay=True)
        st.session_state["cr_beeped"] = len(pending)

    for key, _topic, p in pending:
        level = p.get("level")
        label = f"Nivel {level} · {es.ALERT.get(p['kind'], p['kind'])} · {p['where']}"
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.caption(f"{p['city']}/{p['node']} · {es.CLASS.get(p.get('road_class'), '-')} · "
                       f"{p.get('time') or 'hora desconocida'} · {p['detail']}")
            who = st.multiselect("Despachar a", RECIPIENTS, default=RECIPIENTS if level == LEVEL_CRITICAL else [],
                                 key=f"to_{key}")
            if st.button("Validar y reenviar", key=f"go_{key}", disabled=not who, type="primary"):
                try:
                    _forward(host, port, auth, p, who, operator)
                except Exception as e:  # a failed dispatch must stay pending, not vanish
                    st.error(f"No se pudo enviar el despacho: {e}")
                else:
                    handled.add(key)
                    st.rerun()
            if st.button("Descartar (falsa alarma)", key=f"drop_{key}"):
                handled.add(key)
                st.rerun()

    for node, t in latest_telemetry(messages).items():
        by_class = ", ".join(f"{es.CLASS.get(c, c)}: {n}" for c, n in t["crossings_by_class"].items()) or "sin cruces"
        st.caption(f"Telemetría {node}: {t['crossings']} cruces en {t['window_s']} s ({by_class})")
