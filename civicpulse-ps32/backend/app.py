import json
import time
import math
import threading
import numpy as np
from collections import deque
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import paho.mqtt.client as mqtt

app = FastAPI(title="SVCE CivicPulse Telemetry Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MQTT_BROKER = "broker.hivemq.com"
MQTT_TOPIC = "svce/hyperion2026/asritha_team/telemetry"

# Pre-seeded SVCE Bengaluru Campus Nodes (Wokwi live node overrides matching node_id)
nodes = {
    "SVCE-MAIN-TANK": {
        "node_id": "SVCE-MAIN-TANK",
        "name": "SVCE Admin Block Overhead Tank",
        "type": "water",
        "area": "SVCE Admin Block",
        "lat": 13.1538,
        "lng": 77.6305,
        "fill_pct": 8.0,       # 92% empty -> triggers 90% empty alert
        "gas_ppm": 110,
        "sensor_status": "OK",
        "source": "Wokwi-ESP32-Slot",
        "last_seen": "Ready",
    },
    "SVCE-ECE-BIN": {
        "node_id": "SVCE-ECE-BIN",
        "name": "ECE Dept Block Smart Bin",
        "type": "waste",
        "area": "SVCE ECE Block",
        "lat": 13.1531,
        "lng": 77.6312,
        "fill_pct": 86.0,      # 80-90% filled -> triggers alert
        "gas_ppm": 420,
        "sensor_status": "OK",
        "source": "Campus-Node",
        "last_seen": "Ready",
    },
    "SVCE-CANTEEN-BIN": {
        "node_id": "SVCE-CANTEEN-BIN",
        "name": "SVCE Food Court Compactor Bin",
        "type": "waste",
        "area": "SVCE Canteen",
        "lat": 13.1524,
        "lng": 77.6319,
        "fill_pct": 54.0,      # Medium filled (Yellow)
        "gas_ppm": 290,
        "sensor_status": "OK",
        "source": "Campus-Node",
        "last_seen": "Ready",
    },
    "SVCE-HOSTEL-TANK": {
        "node_id": "SVCE-HOSTEL-TANK",
        "name": "Boys & Girls Hostel Sump Tank",
        "type": "water",
        "area": "SVCE Hostel Zone",
        "lat": 13.1516,
        "lng": 77.6292,
        "fill_pct": 48.0,      # Medium level (Yellow)
        "gas_ppm": 95,
        "sensor_status": "OK",
        "source": "Campus-Node",
        "last_seen": "Ready",
    },
    "SVCE-LIBRARY-BIN": {
        "node_id": "SVCE-LIBRARY-BIN",
        "name": "Central Library & Gate Bin",
        "type": "waste",
        "area": "SVCE Library",
        "lat": 13.1544,
        "lng": 77.6298,
        "fill_pct": 18.0,      # Empty / Low (Green)
        "gas_ppm": 130,
        "sensor_status": "OK",
        "source": "Campus-Node",
        "last_seen": "Ready",
    },
    "SVCE-WORKSHOP-BIN": {
        "node_id": "SVCE-WORKSHOP-BIN",
        "name": "Mechanical Workshop Bin",
        "type": "waste",
        "area": "SVCE Workshop",
        "lat": 13.1520,
        "lng": 77.6301,
        "fill_pct": 82.0,      # 80-90% filled -> triggers alert
        "gas_ppm": 510,
        "sensor_status": "OK",
        "source": "Campus-Node",
        "last_seen": "Ready",
    },
}

history = {}
citizen_reports = []


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def detect_sensor_health(data):
    """Flags hardware faults: out-of-range ultrasonic values, negative readings, or explicit fault status."""
    explicit = str(data.get("sensor_status", "OK")).upper()
    if explicit in ("FAULT", "FAIL", "ERROR", "SENSOR_FAULT"):
        return "SENSOR_FAILURE"
    fill = float(data.get("fill_pct", 0))
    gas = float(data.get("gas_ppm", 0))
    if fill < 0 or fill > 100 or gas < 0 or gas > 5000:
        return "SENSOR_FAILURE"
    return "OK"


def classify_node(n):
    """Returns severity state ('CRITICAL', 'MEDIUM', 'NORMAL', 'FAULT') and human alert message."""
    if n["sensor_status"] == "SENSOR_FAILURE":
        return "FAULT", f"SENSOR FAILURE on {n['node_id']} — Check ultrasonic/MQ-135 wiring!"

    fill = float(n["fill_pct"])
    gas = float(n.get("gas_ppm", 0))

    if n["type"] == "waste":
        if fill >= 80.0:
            gas_note = f" + High Gas ({gas} ppm)" if gas >= 400 else ""
            return "CRITICAL", f"BIN ALERT ({fill}% Full): {n['name']} is 80-90%+ full{gas_note}!"
        elif fill >= 40.0:
            return "MEDIUM", f"Moderate Waste Level ({fill}%)"
        return "NORMAL", f"Bin Empty / Low ({fill}%)"

    # Water Tank logic: 90% empty means <= 10% water remaining
    empty_pct = round(100.0 - fill, 1)
    if empty_pct >= 90.0 or fill <= 10.0:
        return "CRITICAL", f"TANK ALERT ({empty_pct}% Empty / {fill}% Water Left): {n['name']} needs refill!"
    elif fill <= 55.0:
        return "MEDIUM", f"Medium Water Level ({fill}% Water / {empty_pct}% Empty)"
    return "NORMAL", f"Tank Healthy ({fill}% Water)"


def predict_eta(node_id, node_type, fill):
    pts = list(history.get(node_id, []))
    if len(pts) < 3:
        return "Monitoring trend..."
    t = np.array([p[0] for p in pts]) - pts[0][0]
    y = np.array([p[1] for p in pts])
    if t[-1] == 0:
        return "Monitoring trend..."
    slope, _ = np.polyfit(t, y, 1)
    if node_type == "waste" and slope > 0.005:
        mins = max(1, round(((85.0 - fill) / slope) / 60.0))
        return f"Hits 85% full in ~{mins} min"
    if node_type == "water" and slope < -0.005:
        mins = max(1, round(((fill - 10.0) / abs(slope)) / 60.0))
        return f"Hits 90% empty in ~{mins} min"
    return "Steady rate"


def build_smart_collection_route():
    """Greedy nearest-neighbor route starting from SVCE Main Gate for all critical/high bins & tanks."""
    depot = {"lat": 13.1548, "lng": 77.6290, "name": "SVCE Main Gate Utility Depot"}
    targets = []
    for n in nodes.values():
        sev, msg = classify_node(n)
        if sev == "CRITICAL" or (n["type"] == "waste" and n["fill_pct"] >= 75.0) or (n["type"] == "water" and n["fill_pct"] <= 15.0):
            targets.append(n)

    ordered_stops = []
    curr_lat, curr_lng = depot["lat"], depot["lng"]
    total_km = 0.0
    remaining = list(targets)

    while remaining:
        nearest = min(remaining, key=lambda x: haversine_km(curr_lat, curr_lng, x["lat"], x["lng"]))
        leg_km = round(haversine_km(curr_lat, curr_lng, nearest["lat"], nearest["lng"]), 2)
        total_km = round(total_km + leg_km, 2)
        ordered_stops.append({
            "step": len(ordered_stops) + 1,
            "node_id": nearest["node_id"],
            "name": nearest["name"],
            "area": nearest["area"],
            "type": nearest["type"],
            "fill_pct": nearest["fill_pct"],
            "gas_ppm": nearest.get("gas_ppm", 0),
            "lat": nearest["lat"],
            "lng": nearest["lng"],
            "leg_km": leg_km,
            "action": "Empty Smart Bin" if nearest["type"] == "waste" else "Dispatch Water Tanker",
        })
        curr_lat, curr_lng = nearest["lat"], nearest["lng"]
        remaining.remove(nearest)

    return {
        "depot": depot,
        "stops": ordered_stops,
        "total_distance_km": total_km,
        "est_time_mins": max(5, round(total_km * 4 + len(ordered_stops) * 4)),
    }


def ingest_telemetry(raw: dict):
    nid = raw.get("node_id", "SVCE-MAIN-TANK")
    existing = nodes.get(nid, {})
    merged = {
        "node_id": nid,
        "name": raw.get("name", existing.get("name", nid)),
        "type": raw.get("type", existing.get("type", "waste")),
        "area": raw.get("area", raw.get("zone", existing.get("area", "SVCE Campus"))),
        "lat": float(raw.get("lat", existing.get("lat", 13.1535))),
        "lng": float(raw.get("lng", existing.get("lng", 77.6305))),
        "fill_pct": float(raw.get("fill_pct", existing.get("fill_pct", 50.0))),
        "gas_ppm": float(raw.get("gas_ppm", raw.get("quality_idx", existing.get("gas_ppm", 150)))),
        "sensor_status": raw.get("sensor_status", "OK"),
        "source": raw.get("source", "Wokwi-ESP32-Live"),
        "last_seen": time.strftime("%H:%M:%S"),
    }
    merged["sensor_status"] = detect_sensor_health(merged)
    history.setdefault(nid, deque(maxlen=20)).append((time.time(), merged["fill_pct"]))
    nodes[nid] = merged


def start_mqtt():
    def on_connect(client, userdata, flags, reason_code, properties=None):
        print(f"Connected to MQTT ({reason_code}) -> {MQTT_TOPIC}")
        client.subscribe(MQTT_TOPIC)

    def on_message(client, userdata, msg):
        try:
            ingest_telemetry(json.loads(msg.payload.decode()))
        except Exception as e:
            print("MQTT JSON error:", e)

    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_BROKER, 1883, 60)
    client.loop_forever()


threading.Thread(target=start_mqtt, daemon=True).start()


@app.get("/api/dashboard")
def get_dashboard():
    enriched_nodes = []
    alerts = []
    bins_almost_full = 0
    tanks_empty = 0
    sensor_faults = 0

    for n in nodes.values():
        sev, msg = classify_node(n)
        item = dict(n)
        item["severity"] = sev
        item["alert_msg"] = msg
        item["empty_pct"] = round(100.0 - float(n["fill_pct"]), 1)
        item["eta_forecast"] = predict_eta(n["node_id"], n["type"], float(n["fill_pct"]))
        enriched_nodes.append(item)

        if sev == "FAULT":
            sensor_faults += 1
            alerts.append({"severity": "FAULT", "node_id": n["node_id"], "message": msg})
        elif sev == "CRITICAL":
            alerts.append({"severity": "CRITICAL", "node_id": n["node_id"], "message": msg})
            if n["type"] == "waste":
                bins_almost_full += 1
            elif n["type"] == "water":
                tanks_empty += 1

    return {
        "summary": {
            "bins_almost_full": bins_almost_full,
            "tanks_empty": tanks_empty,
            "sensor_faults": sensor_faults,
            "total_nodes": len(enriched_nodes),
        },
        "nodes": enriched_nodes,
        "alerts": alerts,
        "route": build_smart_collection_route(),
        "reports": citizen_reports[:10],
    }


@app.post("/api/simulate/{mode}")
def simulate_event(mode: str):
    """Test controls to simulate friend's Wokwi readings for bins, tanks, gas spikes, or sensor failure."""
    if mode == "bin_full":
        ingest_telemetry({"node_id": "SVCE-ECE-BIN", "fill_pct": 88.0, "gas_ppm": 485, "sensor_status": "OK", "source": "Test-Sim"})
    elif mode == "tank_empty":
        ingest_telemetry({"node_id": "SVCE-MAIN-TANK", "fill_pct": 7.0, "gas_ppm": 105, "sensor_status": "OK", "source": "Test-Sim"})
    elif mode == "sensor_fail":
        ingest_telemetry({"node_id": "SVCE-WORKSHOP-BIN", "fill_pct": -1.0, "gas_ppm": 9999, "sensor_status": "FAULT", "source": "Test-Sim"})
    elif mode == "reset_all":
        ingest_telemetry({"node_id": "SVCE-ECE-BIN", "fill_pct": 30.0, "gas_ppm": 140, "sensor_status": "OK", "source": "Reset"})
        ingest_telemetry({"node_id": "SVCE-MAIN-TANK", "fill_pct": 78.0, "gas_ppm": 95, "sensor_status": "OK", "source": "Reset"})
        ingest_telemetry({"node_id": "SVCE-WORKSHOP-BIN", "fill_pct": 45.0, "gas_ppm": 210, "sensor_status": "OK", "source": "Reset"})
    return {"ok": True}


@app.post("/api/report")
def add_report(report: dict):
    report["timestamp"] = time.strftime("%H:%M:%S")
    citizen_reports.insert(0, report)
    return {"ok": True}
import os
from fastapi.staticfiles import StaticFiles

frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
import os
import webbrowser
import uvicorn
from fastapi.staticfiles import StaticFiles

# Serve only the frontend files at the root URL (/)
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

if __name__ == "__main__":
    url = "http://127.0.0.1:8000"
    print(f"\n🚀 SVCE CivicPulse is live! Open website: {url}\n")
    webbrowser.open(url)
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)