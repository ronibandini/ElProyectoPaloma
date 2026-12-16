# 🕊️ El Proyecto Paloma

### Local AI surveillance, environmental monitoring and information dashboard

**Version 1.1 · LattePanda Mu · Python · YOLO11n · H.265 · GPL**

El Proyecto Paloma is an experimental local monitoring system built around a LattePanda Mu. It combines IP camera streams, local computer vision, gas sensing, weather information and news feeds in a single web dashboard.

The system detects people and dogs using YOLO11n, archives recognition events as JPG images and CSV records, and monitors environmental data through a DFRobot MiCS-4514 sensor.

Weather and news information are retrieved periodically from external sources.



## ✨ Features

- 📹 **IP camera monitoring:** H.265 RTSP streams from an NVR.
- 🧠 **Local AI inference:** YOLO11n object detection using PyTorch and Ultralytics.
- 🧍 **Person recognition:** Detects people in camera frames.
- 🐕 **Animal detection:** Includes dog detection.
- 📸 **Event snapshots:** Saves small and full-resolution JPG images.
- 📊 **CSV logging:** Stores timestamped recognition events.
- 📈 **Accumulated statistics:** Counts person and dog events.
- 🌫️ **Gas monitoring:** DFRobot SEN0377 / MiCS-4514, measuring CO and NO₂ estimates.
- 🐦 **Paloma indicator:** ASCII pigeon changes appearance when configured gas thresholds are exceeded.
- 🌦️ **Weather information:** Buenos Aires temperature and rain data from Open-Meteo.
- 📰 **News feed:** Latest headline from Clarín RSS.
- 🌐 **Web dashboard:** Live camera status, recognition statistics, gas readings, weather and news.
- 💾 **Disk monitoring:** Displays available storage.
- 🔄 **Camera groups:** Switch between CAM 0–3 and CAM 4–7.

## 🏗️ Architecture

```mermaid
flowchart LR
    RTSP[IP Cameras / RTSP]
    GAS[MiCS-4514 Sensor]
    WEATHER[Open-Meteo API]
    NEWS[Clarín RSS]

    MU[LattePanda Mu]

    YOLO[YOLO11n Inference]
    PROCESS[Data Processing]

    JPG[JPG Snapshots]
    CSV[CSV Event Log]
    DASH[Web Dashboard]

    RTSP --> MU
    GAS --> MU
    WEATHER --> MU
    NEWS --> MU

    MU --> YOLO
    MU --> PROCESS

    YOLO --> JPG
    YOLO --> CSV
    PROCESS --> DASH
    JPG --> DASH
    CSV --> DASH
```

## 🧠 Person and Object Detection

The application captures frames from RTSP camera streams and processes them locally using YOLO11n.

Detection pipeline:

1. Capture a camera frame through FFmpeg.
2. Decode the H.265 video frame using OpenCV.
3. Run local YOLO11n inference.
4. Filter the results for the configured classes.
5. Register detection events.
6. Save event images and CSV records.

The model uses the COCO class identifiers:

| Class | ID |
|---|---:|
| Person | 0 |
| Dog | 16 |

The confidence threshold is configurable.

### Detection output

When a person is detected:

- A reduced-resolution JPG is saved.
- A full-resolution JPG is captured from the corresponding main stream.
- An event record is appended to `detections.csv`.

When a dog is detected, a reduced-resolution image is saved.

The dashboard highlights the camera where a detection is currently active.

## 📹 Camera Configuration

The system uses RTSP streams exposed by the W-NVR K8210-3WS.

The original camera group uses the NVR substreams:

| Camera | Stream |
|---|---|
| CAM 0 | `ch1_1.264` |
| CAM 1 | `ch2_1.264` |
| CAM 2 | `ch3_1.264` |
| CAM 3 | `ch0_1.264` |

The second group uses:

| Camera | Stream |
|---|---|
| CAM 4 | `ch4_0.264` |
| CAM 5 | `ch5_0.264` |
| CAM 6 | `ch6_0.264` |
| CAM 7 | `ch7_0.264` |

The dashboard provides a control to switch between the two camera groups.

Configure the NVR address and credentials in `rtspMonitor.py`. Avoid committing actual passwords or private network credentials to a public repository.

Example:

```python
cameraUrls = [
    "rtsp://USER:PASSWORD@192.168.1.16:80/ch1_1.264",
    "rtsp://USER:PASSWORD@192.168.1.16:80/ch2_1.264",
    "rtsp://USER:PASSWORD@192.168.1.16:80/ch3_1.264",
    "rtsp://USER:PASSWORD@192.168.1.16:80/ch0_1.264",
]
```

Full-resolution streams are derived from the corresponding main-stream paths.

## 🌫️ Gas Monitoring

The project integrates the DFRobot Gravity SEN0377, based on the MiCS-4514 sensor.

The sensor provides estimates for:

- CO — Carbon monoxide
- NO₂ — Nitrogen dioxide

### Hardware

| Parameter | Value |
|---|---|
| Board | LattePanda Mu |
| Carrier | DFRobot Lite Carrier |
| Sensor | DFRobot SEN0377 |
| Interface | I²C |
| Linux I²C bus | 5 |
| I²C address | `0x75` |
| Polling interval | 5 seconds |

The gas sensor runs in a dedicated background thread. Its calibration does not block camera monitoring or the web server.

During calibration, the dashboard displays a waiting state.

### Paloma indicator

The ASCII pigeon is an experimental visual indicator.

When a configured CO or NO₂ threshold is exceeded, the pigeon changes to a crossed-eye, horizontal representation.

Thresholds are configured in `rtspMonitor.py`:

```python
coHazardThresholdPpm = None
no2HazardThresholdPpm = None
```

Set the desired experimental thresholds explicitly. `None` disables the corresponding alert.

**Important:** The MiCS-4514 and its software-derived ppm estimates are for experimental environmental monitoring. This system is not a certified gas alarm. Keep certified CO detection equipment installed.

## 🌦️ Weather Information

The dashboard retrieves Buenos Aires weather information from [Open-Meteo](https://open-meteo.com/).

Displayed information includes:

- Current temperature.
- Rain and precipitation information.
- Precipitation probability, when available.

The weather widget refreshes every five minutes.

API documentation: https://open-meteo.com/en/docs

## 📰 News Feed

The news widget retrieves one latest headline from Clarín's RSS feed:

https://www.clarin.com/rss/lo-ultimo/

The dashboard displays the headline with a link to the original article.

The feed is refreshed every five minutes.

## 📊 Dashboard

The Flask web interface provides:

- Live camera snapshots.
- Active detection indication.
- Accumulated person and dog statistics.
- Latest recognition information.
- Available disk space.
- Gas sensor readings and Paloma status.
- Buenos Aires weather.
- Latest Clarín headline.

The dashboard is accessible from devices on the same local network.

Default address:

```text
http://LATTEPANDA_IP:8765
```

## 💾 Data Storage

Recognition events are stored locally.

### Directory structure

```text
ElProyectoPaloma/
│
├── rtspMonitor.py
├── retro.html
├── requirements.txt
├── README.md
│
├── detections.csv
├── gasReadings.csv
├── palomaStats.json
│
└── detections/
    ├── 1_small.jpg
    ├── 1_full.jpg
    ├── 2_small.jpg
    └── 2_full.jpg
```

### Recognition CSV

`detections.csv`

| Field | Description |
|---|---|
| id | Unique event identifier |
| timestamp | Date and time |
| cam | Camera number |
| class | Detected class |
| smallImage | Reduced-resolution image |
| fullImage | Full-resolution image |

### Gas CSV

`gasReadings.csv` stores timestamped sensor readings, including CO and NO₂ estimates, raw sensor values, ratios and hazard state.

### Statistics

`palomaStats.json` stores accumulated detection statistics and peak values across restarts.

## 🔧 Hardware Requirements

| Component | Purpose |
|---|---|
| LattePanda Mu | Main computer |
| DFRobot Lite Carrier | I/O and connectivity |
| W-NVR K8210-3WS | Camera streams |
| IP cameras | Video acquisition |
| DFRobot SEN0377 | Gas monitoring |
| Ethernet connection | Network access |

## 💻 Software Requirements

- Ubuntu Linux
- Python 3
- FFmpeg
- OpenCV
- Flask
- PyTorch
- Torchvision
- Ultralytics YOLO
- NumPy
- DFRobot MiCS Python library
- SMBus / I²C support

## 🚀 Installation

### 1. Install system packages

```bash
sudo apt update

sudo apt install -y \
    ffmpeg \
    i2c-tools \
    python3-pip \
    python3-smbus \
    python3-serial
```

### 2. Install Python dependencies

The project uses system Python without a virtual environment.

```bash
python3 -m pip install --break-system-packages --upgrade pip

python3 -m pip install \
    --break-system-packages \
    -r requirements.txt
```

For CPU-only PyTorch installations:

```bash
python3 -m pip install \
    --break-system-packages \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install the DFRobot sensor driver

```bash
cd /home/roni

git clone https://github.com/DFRobot/DFRobot_MICS.git
```

The application expects the driver at:

```text
/home/roni/DFRobot_MICS/python/raspberrypi/DFRobot_MICS.py
```

### 4. Configure I²C permissions

Enable access to the I²C device:

```bash
sudo usermod -aG i2c $USER
```

Log out and reconnect for the group change to take effect.

Verify the sensor:

```bash
i2cdetect -y -r 5
```

The sensor should appear at address `0x75`.

### 5. Configure camera streams

Edit the RTSP URLs in `rtspMonitor.py`.

Use the correct NVR IP address, username and password.

### 6. Run

```bash
python3 rtspMonitor.py
```

Open the dashboard:

```text
http://LATTEPANDA_IP:8765
```

The YOLO model is loaded locally using Ultralytics. On first launch, the model may need to be downloaded if it is not already present.

## ⚙️ Configuration

Main settings are defined near the beginning of `rtspMonitor.py`.

| Parameter | Purpose |
|---|---|
| `cameraUrls` | RTSP camera addresses |
| `captureInterval` | Camera polling interval |
| `confidenceThreshold` | YOLO confidence threshold |
| `gasEnabled` | Enable gas sensor |
| `gasI2cBus` | I²C bus number |
| `gasI2cAddress` | Sensor address |
| `gasPollInterval` | Gas polling interval |
| `coHazardThresholdPpm` | CO alert threshold |
| `no2HazardThresholdPpm` | NO₂ alert threshold |
| `endpointUrl` | Optional event notification endpoint |
| `camsToCallEndpoint` | Camera notification mask |

The camera notification mask contains eight positions, mapping from left to right to CAM 0–7. A `1` enables notifications for that camera; a `0` disables them.

## 🔌 Optional HTTP Notifications

The project supports an optional HTTP endpoint for recognition and gas alerts.

Configure:

```python
endpointUrl = "https://your-endpoint.example/events"
camsToCallEndpoint = "11111111"
```

Camera notifications are sent asynchronously.

Recognition event JSON includes:

- Event ID
- Timestamp
- Camera number
- Detected class
- Small image path
- Full image path

Gas alerts include sensor, gas type, measured value, configured threshold and timestamp.

## 🧪 Troubleshooting

| Problem | Check |
|---|---|
| No camera image | Verify RTSP URL and NVR credentials |
| FFmpeg timeout | Check NVR connectivity and stream availability |
| YOLO model unavailable | Verify model download and PyTorch installation |
| Sensor not detected | Check I²C bus, address and wiring |
| Permission denied on I²C | Check `i2c` group membership |
| Gas sensor calibration pending | Allow the sensor calibration routine to finish |
| Dashboard inaccessible | Check Flask binding and firewall port 8765 |
| No event images | Check disk permissions and available storage |

## 📚 Related Projects

El Proyecto Paloma belongs to a collection of experimental machines combining local AI, electronics, computer vision, sensors and unconventional interfaces.

### 🧠 Machine Learning and AI

- 🎧 [Reggaeton Be Gone](https://github.com/ronibandini/reggaetonBeGone) — Edge Machine Learning audio classification and Bluetooth experimentation.
- 🚪 [RinGPT](https://github.com/ronibandini/rinGPT) — AI-powered doorbell and autonomous receptionist.
- 👁️ [Jev WiFi Analyzer](https://github.com/ronibandini) — AI-powered Wi-Fi analysis using local hardware and machine learning.


### 👤 More projects

Explore the complete collection:

https://github.com/ronibandini

## 📖 References and Documentation

- [LattePanda Mu](https://docs.lattepanda.com/content/mu_edition/)
- [DFRobot Lite Carrier Board](https://www.dfrobot.com/product-2822.html)
- [DFRobot MiCS-4514 Python Library](https://github.com/DFRobot/DFRobot_MICS)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [Open-Meteo API](https://open-meteo.com/en/docs)
- [Clarín RSS](https://www.clarin.com/rss/lo-ultimo/)
- [FFmpeg](https://ffmpeg.org/documentation.html)
- [Flask](https://flask.palletsprojects.com/)

## 📜 License

GPL License.

See the repository's `LICENSE` file for the applicable license terms.

## 👤 Author

**Roni Bandini**

Maker · AI Developer · Electronic Artist · Writer

Buenos Aires, Argentina.

- GitHub: [@ronibandini](https://github.com/ronibandini)
- Medium: [bandini.medium.com](https://bandini.medium.com/)
- X: [@RoniBandini](https://x.com/RoniBandini)
- Instagram: [@ronibandini](https://www.instagram.com/ronibandini/)


