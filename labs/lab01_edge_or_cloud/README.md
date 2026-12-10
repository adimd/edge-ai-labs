# Lab 1: Edge or cloud?

**Block A, Foundations** · Laptop only · About 2 hours · Feeds Assignment 1

## Aim

Measure, with your own numbers, why some AI should run on the device: how long each decision takes and how many bytes leave the device when a gesture model runs locally versus on a server.

**Hand in:** the two results tables below, the BLERP table, and your exit-ticket answer.

## Theory

An edge device can send raw sensor data to a server (the cloud) or decide on the device and send only the result. The five classic reasons to decide on the device are **BLERP**:

| Letter | Reason | What you measure today |
| --- | --- | --- |
| B | Bandwidth | Bytes per window and per day |
| L | Latency | Milliseconds per decision |
| E | Economics | Cost of data and servers (worked from bytes) |
| R | Reliability | What happens if the network is slow or down |
| P | Privacy | Whether raw data leaves the device |

**Worked example.** A motion sensor gives 6 axes at 50 Hz. A 2-second window has 100 × 6 = 600 values. Sent as int16 that is 1,200 bytes. One window after another all day is 43,200 windows, so 1,200 × 43,200 ≈ 51.8 MB a day. Sending only the decision (1 byte) is 43.2 KB a day: about 1,200 times less.

## Procedure

1. Set up the repo once (see the main README), then from the repo root run:

   ```
   python labs/lab01_edge_or_cloud/lab01.py
   ```

   The script trains a small gesture model, starts a FastAPI server on port 8765, times 100 decisions on the device and 100 through the server, and counts bytes.
2. The server adds a pretend network delay of 40 ms. Run again with a slower network, for example:

   ```
   NETWORK_DELAY_MS=150 python labs/lab01_edge_or_cloud/lab01.py
   ```

   On Windows PowerShell: `$env:NETWORK_DELAY_MS=150; python labs/lab01_edge_or_cloud/lab01.py`
3. Read `server.py`. Find where the delay is added and where the model runs.
4. Optional: run the server on a teammate's laptop (`uvicorn server:app --host 0.0.0.0 --port 8765` in this folder), set `NETWORK_DELAY_MS=0`, and change `url` in `lab01.py` to their IP address. Now the delay is a real Wi-Fi network.

## Results

| Network delay (ms) | On device (ms per decision) | In the cloud (ms per decision) | Cloud ÷ device |
| --- | --- | --- | --- |
| 40 | | | |
| 150 | | | |
| Real Wi-Fi (optional) | | | |

| What leaves the device | Bytes per window | MB per day |
| --- | --- | --- |
| Raw window as JSON | | |
| Raw window as int16 | | |
| 30 features | | |
| Decision only | | |

**BLERP table.** For each letter, one sentence using a number from your tables.

**What you should see:** the device takes well under 1 ms; the cloud takes the network delay plus a few ms. JSON is about 10 times larger than int16.

## Viva questions

1. Why is the raw window as JSON so much larger than as int16?
2. Your doorbell sends features instead of raw audio. Which BLERP letters does that help, and which does it not?
3. Give one case where the cloud is still the better choice.
4. What happens to each design when the Wi-Fi drops for ten minutes?

## Exit ticket

The doorbell must answer a visitor within 300 ms. Using your numbers, can it rely on the cloud? Say what would have to be true.
