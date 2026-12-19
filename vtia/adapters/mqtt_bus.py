"""MQTT transport (paho-mqtt). The rest of the code only sees `publish(topic, payload)`."""
import json
import threading
from collections import deque


def _client(host: str, port: int, client_id: str, username: str | None, password: str | None, tls: bool,
            persistent: bool = False):
    import paho.mqtt.client as mqtt
    # persistent: the broker keeps this client's QoS 1 messages while it is offline, so a control room that
    # starts late (or restarts) still receives the alerts it missed. Needs a fixed client_id.
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=not persistent)
    if username:
        client.username_pw_set(username, password)
    if tls:
        client.tls_set()
    client.connect(host, port, keepalive=30)
    return client


class MqttPublisher:
    """Publishes JSON payloads with QoS 1. Use as a context manager so queued messages are flushed."""

    def __init__(self, host: str = "localhost", port: int = 1883, client_id: str = "vtia-node",
                 username: str | None = None, password: str | None = None, tls: bool = False):
        self._client = _client(host, port, client_id, username, password, tls)
        self._client.loop_start()

    def publish(self, topic: str, payload: dict, retain: bool = False) -> None:
        info = self._client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1, retain=retain)
        info.wait_for_publish(timeout=10)
        if not info.is_published():
            raise TimeoutError(f"MQTT broker did not acknowledge {topic}")

    def close(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class MqttSubscriber:
    """Keeps the latest `keep` messages of a topic filter, parsed from JSON, for a UI to poll."""

    def __init__(self, topic_filter: str, host: str = "localhost", port: int = 1883, client_id: str = "vtia-control",
                 username: str | None = None, password: str | None = None, tls: bool = False, keep: int = 500):
        self.messages: deque[tuple[str, dict]] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._client = _client(host, port, client_id, username, password, tls, persistent=True)
        self._client.on_message = self._on_message
        self.connected = False
        self.error: str | None = None  # why the broker refused us (bad credentials...), for the UI to show

        def on_connect(c, _userdata, _flags, reason, _props=None):
            self.connected = not reason.is_failure
            self.error = str(reason) if reason.is_failure else None
            if self.connected:
                c.subscribe(topic_filter, qos=1)  # also after a reconnect

        self._client.on_connect = on_connect
        self._client.on_disconnect = lambda *_: setattr(self, "connected", False)
        self._client.loop_start()

    def _on_message(self, _client, _userdata, msg) -> None:
        try:
            payload = json.loads(msg.payload)
        except ValueError:
            return  # not ours; a control room must not crash on a stray message
        with self._lock:
            self.messages.append((msg.topic, payload))

    def snapshot(self) -> list[tuple[str, dict]]:
        with self._lock:
            return list(self.messages)

    def close(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()
