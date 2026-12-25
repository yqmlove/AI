"""
Builds the simulated network: sites, gateways, devices, profiles and destinations.

Everything is generated from a seed, so a scenario is fully reproducible.
"""

import math
import random
from dataclasses import dataclass, field

SITE_NAMES = ["Warehouse North", "Warehouse South", "Cold Storage", "Main Campus", "Distribution Hub"]
SITE_SPACING_KM = 15.0          # far enough apart that sites do not share coverage
SITE_SIZE_KM = 3.0             # with 4 gateways, most uplinks are heard by ~2 gateways


@dataclass
class Gateway:
    gateway_id: str
    eui: str
    site: str
    x: float
    y: float
    rf_region: str = "US915"
    subbands: list = field(default_factory=lambda: [2])
    backhaul_up: bool = True
    cert_expiry: int = 4 * 10**9      # epoch seconds; far future by default
    time_sync: bool = True            # GPS / PTP lock
    drift_since: int = None           # when time sync was lost
    connected: bool = True
    last_seen: int = 0


@dataclass
class Device:
    device_id: str
    dev_eui: str
    site: str
    x: float
    y: float
    device_class: str                 # A, B or C
    activation: str                   # OTAA or ABP
    lorawan_version: str
    service_profile: str
    destination: str
    rf_region: str = "US915"
    subband: int = 2
    interval_s: int = 600
    app_key: str = ""                 # key the network server has
    device_app_key: str = ""          # key burned into the device
    joined: bool = True
    data_rate: int = 1
    device_fcnt: int = 0              # counter the device sends next
    server_last_fcnt: int = -1        # last counter the network server accepted
    next_tx: int = 0
    beacon_locked: bool = True
    snr_history: list = field(default_factory=list)
    created_at: int = 0


@dataclass
class ServiceProfile:
    name: str
    adr_margin_db: float = 10.0
    add_gw_metadata: bool = True


@dataclass
class Destination:
    name: str
    rule_name: str
    role_arn: str
    role_valid: bool = True


def _hex(rng, n):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def build_network(seed, gateways_per_site=4, devices_per_site=40):
    rng = random.Random(seed)
    gateways, devices = [], []
    profiles = {
        "sp-standard": ServiceProfile("sp-standard"),
        "sp-low-power": ServiceProfile("sp-low-power"),
    }
    destinations = {
        "dest-telemetry": Destination("dest-telemetry", "TelemetryToKinesis",
                                      "arn:aws:iam::123456789012:role/IoTWirelessTelemetryRole"),
        "dest-alarms": Destination("dest-alarms", "AlarmsToSNS",
                                   "arn:aws:iam::123456789012:role/IoTWirelessAlarmsRole"),
    }

    for s, site in enumerate(SITE_NAMES):
        ox, oy = s * SITE_SPACING_KM, 0.0
        # gateways on a rough grid so the site is covered, usually by 2+ gateways
        for g in range(gateways_per_site):
            gx = ox + (0.5 + (g % 2)) * SITE_SIZE_KM / 2 + rng.uniform(-0.2, 0.2)
            gy = oy + (0.5 + (g // 2)) * SITE_SIZE_KM / 2 + rng.uniform(-0.2, 0.2)
            gateways.append(Gateway(f"gw-{s + 1}{g + 1:02d}", _hex(rng, 16), site, gx, gy))
        for d in range(devices_per_site):
            dclass = rng.choices(["A", "B", "C"], [0.8, 0.1, 0.1])[0]
            activation = "ABP" if rng.random() < 0.2 else "OTAA"
            key = _hex(rng, 32)
            # a few devices sit near the edge of the site, where links are weak
            edge = rng.random() < 0.15
            spread = SITE_SIZE_KM * (1.6 if edge else 1.0)
            dx = ox + SITE_SIZE_KM / 2 + rng.uniform(-spread / 2, spread / 2)
            dy = oy + SITE_SIZE_KM / 2 + rng.uniform(-spread / 2, spread / 2)
            devices.append(Device(
                device_id=f"dev-{s + 1}{d + 1:03d}",
                dev_eui=_hex(rng, 16),
                site=site, x=dx, y=dy,
                device_class=dclass,
                activation=activation,
                lorawan_version=rng.choice(["1.0.3", "1.0.4", "1.1"]),
                service_profile="sp-low-power" if edge or rng.random() < 0.3 else "sp-standard",
                destination="dest-alarms" if rng.random() < 0.2 else "dest-telemetry",
                interval_s=rng.choice([300, 600, 900]),
                app_key=key, device_app_key=key,
                device_fcnt=rng.randint(100, 5000),
            ))
    for dev in devices:
        dev.server_last_fcnt = dev.device_fcnt - 1
    return gateways, devices, profiles, destinations


def distance_km(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)
