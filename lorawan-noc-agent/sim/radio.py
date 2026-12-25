"""
Simple LoRa radio model for the US915 band.

Good enough to produce realistic-looking RSSI, SNR and packet loss; not a
substitute for a real propagation model.
"""

import math

# US915 125 kHz uplink data rates: DR -> spreading factor
DR_TO_SF = {0: 10, 1: 9, 2: 8, 3: 7}

# Minimum SNR (dB) a gateway needs to demodulate each spreading factor
SNR_THRESHOLD = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0}

NOISE_FLOOR_DBM = -117.0      # 125 kHz bandwidth, typical gateway noise figure
TX_POWER_DBM = 14.0
INDOOR_LOSS_DB = 6.0          # most sensors are inside buildings
MAX_SNR = 10.0


def us915_uplink_channel_mhz(channel):
    """Frequency of a 125 kHz US915 uplink channel (0-63)."""
    return round(902.3 + 0.2 * channel, 1)


def subband_channels(subband):
    """US915 subbands are numbered 1-8, each with 8 consecutive 125 kHz channels."""
    first = (subband - 1) * 8
    return list(range(first, first + 8))


def channel_subband(channel):
    return channel // 8 + 1


def path_loss_db(distance_km):
    """Log-distance path loss, roughly suburban, with 1 km reference."""
    d = max(distance_km, 0.05)
    return 128.95 + 10 * 2.8 * math.log10(d)


def link(distance_km, rng, shadowing_db=4.0):
    """RSSI and SNR of one transmission at one gateway."""
    rssi = TX_POWER_DBM - INDOOR_LOSS_DB - path_loss_db(distance_km) + rng.gauss(0, shadowing_db)
    snr = min(MAX_SNR, rssi - NOISE_FLOOR_DBM + rng.gauss(0, 1.0))
    return round(rssi, 1), round(snr, 1)


def demodulates(snr, dr):
    return snr >= SNR_THRESHOLD[DR_TO_SF[dr]]


def adr_data_rate(max_snr, margin_db):
    """Highest data rate whose required SNR still leaves `margin_db` of headroom."""
    best = 0
    for dr in sorted(DR_TO_SF):
        if max_snr - SNR_THRESHOLD[DR_TO_SF[dr]] >= margin_db:
            best = dr
    return best
