# El Proyecto Paloma
# NVR RTSP Dashboard with gas monitor, news, weather and AI recognition
# Roni Bandini, 12/2026
# GPL License

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, send_from_directory
from ultralytics import YOLO

baseDir = Path(__file__).resolve().parent
csvPath = baseDir / "detections.csv"
imageDir = baseDir / "detections"

# Set RTSP links here using rtsp://admin:password@IP:PORT/ch1_0.264

cameraGroups = {
    0: {
        0: "rtsp://192.168.1.16:80/ch1_1.264",
        1: "rtsp://192.168.1.16:80/ch2_1.264",
        2: "rtsp://192.168.1.16:80/ch3_1.264",
        3: "rtsp://192.168.1.16:80/ch0_1.264",
    },
    1: {
        4: "rtsp://192.168.1.16:80/ch4_1.264",
        5: "rtsp://192.168.1.16:80/ch5_1.264",
        6: "rtsp://192.168.1.16:80/ch6_1.264",
        7: "rtsp://192.168.1.16:80/ch7_1.264",
    },
}
activeCameraGroup = 0
activeCameraNumbers = list(cameraGroups[activeCameraGroup])
fullResolutionUrls = {
    0: "rtsp://192.168.1.16:80/ch1_0.264",
    1: "rtsp://192.168.1.16:80/ch2_0.264",
    2: "rtsp://192.168.1.16:80/ch3_0.264",
    3: "rtsp://192.168.1.16:80/ch0_0.264",
    4: "rtsp://192.168.1.16:80/ch4_0.264",
    5: "rtsp://192.168.1.16:80/ch5_0.264",
    6: "rtsp://192.168.1.16:80/ch6_0.264",
    7: "rtsp://192.168.1.16:80/ch7_0.264",
}

# General Settings

captureInterval = 2 # seconds
captureTimeout = 20
confidenceThreshold = 0.70 
imageWidth = 960
eventHistoryLimit = 30
classNames = {0: "person", 16: "dog"}
nextEventId = 1

# Configure the optional HTTP endpoint and the eight camera switches here.
endpointUrl = ""
camsToCallEndpoint = "00000000"  # Left to right: CAM 0 through CAM 7.
endpointTimeout = 8

# DFRobot SEN0377 / MiCS-4514 settings
gasEnabled = True
gasI2cBus = 5
gasI2cAddress = 0x75
gasDriverPath = Path("/home/roni/DFRobot_MICS/python/raspberrypi")
gasPollInterval = 5
# Set these to None to disable the corresponding experimental endpoint alert.
coHazardThresholdPpm = None
no2HazardThresholdPpm = None

app = Flask(__name__, static_folder=None)
stateLock = threading.Lock()
monitorState = {
    "running": False,
    "modelReady": False,
    "modelName": "",
    "lastCycle": None,
    "cameras": {},
    "events": [],
    "latestEvent": None,
    "stats": {
        "totalPersonEvents": 0,
        "totalDogEvents": 0,
        "maxPeopleAnyCamera": 0,
        "maxPeopleCamera": None,
        "maxObjectsAnyCamera": 0,
        "maxObjectsCamera": None,
        "maxPeopleByCamera": {str(camNumber): 0 for camNumber in range(8)},
        "maxObjectsByCamera": {str(camNumber): 0 for camNumber in range(8)},
    },
    "error": None,
    "weather": {"temperature": None, "rain": None, "precipitationProbability": None, "updated": None, "error": None},
    "news": {"title": None, "link": None, "published": None, "updated": None, "error": None},
    "gas": {
        "status": "starting",
        "message": "Starting gas sensor",
        "coPpm": None,
        "no2Ppm": None,
        "oxRaw": None,
        "redRaw": None,
        "oxRatio": None,
        "redRatio": None,
        "updated": None,
        "hazard": False,
    },
}

gasCsvPath = baseDir / "gasReadings.csv"
statsPath = baseDir / "palomaStats.json"
gasHazardStates = {"CO": False, "NO2": False}
widgetRefreshInterval = 300
weatherUrl = ("https://api.open-meteo.com/v1/forecast?latitude=-34.6037&longitude=-58.3816"
              "&current=temperature_2m,rain,precipitation&hourly=precipitation_probability"
              "&forecast_days=1&timezone=America%2FArgentina%2FBuenos_Aires")
newsFeedUrl = "https://www.clarin.com/rss/lo-ultimo/"

objectStates = {
    camNumber: {
        className: {"active": False, "missStreak": 0}
        for className in classNames.values()
    }
    for camNumber in range(8)
}


def initializeCsv():
    global nextEventId

    imageDir.mkdir(parents=True, exist_ok=True)
    fieldNames = ["id", "timestamp", "cam", "class", "smallImage", "fullImage"]
    existingRows = []

    if csvPath.exists() and csvPath.stat().st_size > 0:
        with csvPath.open("r", newline="", encoding="utf-8") as csvFile:
            reader = csv.DictReader(csvFile)
            existingRows = list(reader)

        migratedRows = []
        for rowNumber, row in enumerate(existingRows, start=1):
            migratedRows.append({
                "id": row.get("id") or str(rowNumber),
                "timestamp": row.get("timestamp", ""),
                "cam": row.get("cam", ""),
                "class": row.get("class", "person"),
                "smallImage": row.get("smallImage") or row.get("image", ""),
                "fullImage": row.get("fullImage", ""),
            })
        existingRows = migratedRows

    with csvPath.open("w", newline="", encoding="utf-8") as csvFile:
        writer = csv.DictWriter(csvFile, fieldnames=fieldNames)
        writer.writeheader()
        writer.writerows(existingRows)

    validIds = [int(row["id"]) for row in existingRows if str(row.get("id", "")).isdigit()]
    nextEventId = max(validIds, default=0) + 1

    savedStats = {}
    if statsPath.exists():
        try:
            savedStats = json.loads(statsPath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            savedStats = {}

    personEvents = sum(1 for row in existingRows if row.get("class") == "person")
    dogEvents = sum(1 for row in existingRows if row.get("class") == "dog")
    with stateLock:
        monitorState["stats"].update({
            "totalPersonEvents": int(savedStats.get("totalPersonEvents", personEvents)),
            "totalDogEvents": int(savedStats.get("totalDogEvents", dogEvents)),
            "maxPeopleAnyCamera": int(savedStats.get("maxPeopleAnyCamera", 0)),
            "maxPeopleCamera": savedStats.get("maxPeopleCamera"),
            "maxObjectsAnyCamera": int(savedStats.get("maxObjectsAnyCamera", 0)),
            "maxObjectsCamera": savedStats.get("maxObjectsCamera"),
            "maxPeopleByCamera": savedStats.get("maxPeopleByCamera", {str(camNumber): 0 for camNumber in range(8)}),
            "maxObjectsByCamera": savedStats.get("maxObjectsByCamera", {str(camNumber): 0 for camNumber in range(8)}),
        })

    with stateLock:
        for row in existingRows[-eventHistoryLimit:]:
            eventId = int(row["id"]) if str(row.get("id", "")).isdigit() else 0
            camNumber = int(row["cam"]) if str(row.get("cam", "")).isdigit() else 0
            className = row.get("class") or "person"
            event = {
                "id": eventId,
                "timestamp": row.get("timestamp", ""),
                "cam": camNumber,
                "class": className,
                "smallImage": row.get("smallImage", ""),
                "fullImage": row.get("fullImage", ""),
                "image": row.get("smallImage", ""),
                "message": f"{className.upper()} DETECTED — CAM {camNumber}",
            }
            monitorState["events"].insert(0, event)
        if monitorState["events"]:
            monitorState["latestEvent"] = monitorState["events"][0]


def saveJpeg(frame, imagePath, quality=90):
    imageOk, encodedImage = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not imageOk:
        return False
    imagePath.write_bytes(encodedImage.tobytes())
    return True


def callEndpoint(event):
    if not endpointUrl or len(camsToCallEndpoint) != 8:
        return
    camNumber = event["cam"]
    if camNumber < 0 or camNumber > 7 or camsToCallEndpoint[camNumber] != "1":
        return

    payload = json.dumps({
        "id": event["id"],
        "timestamp": event["timestamp"],
        "cam": camNumber,
        "class": event["class"],
        "smallImage": event["smallImage"],
        "fullImage": event["fullImage"],
    }).encode("utf-8")
    request = urllib.request.Request(
        endpointUrl,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=endpointTimeout) as response:
            print(f"[ENDPOINT] CAM {camNumber} event {event['id']} returned HTTP {response.status}", flush=True)
    except Exception as error:
        print(f"[ENDPOINT] CAM {camNumber} event {event['id']} failed: {error}", flush=True)


def recordDetection(camNumber, className, smallFrame):
    global nextEventId

    eventId = nextEventId
    nextEventId += 1
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    smallImageName = f"{eventId}_small.jpg"
    fullImageName = f"{eventId}_full.jpg" if className == "person" else ""
    smallImagePath = imageDir / smallImageName
    fullImagePath = imageDir / fullImageName if fullImageName else None
    smallImageRelativePath = f"detections/{smallImageName}"
    fullImageRelativePath = f"detections/{fullImageName}" if fullImageName else ""

    if not saveJpeg(smallFrame, smallImagePath):
        smallImageRelativePath = ""
        print(f"[IMAGE] Could not encode small image for event {eventId}", flush=True)

    if className == "person":
        fullFrame = captureFrame(fullResolutionUrls[camNumber])
        if fullFrame is not None:
            if not saveJpeg(fullFrame, fullImagePath, quality=95):
                fullImageRelativePath = ""
                print(f"[IMAGE] Could not encode full-resolution image for event {eventId}", flush=True)
        else:
            fullImageRelativePath = ""
            print(f"[IMAGE] Full-resolution capture failed for CAM {camNumber}", flush=True)

    with csvPath.open("a", newline="", encoding="utf-8") as csvFile:
        writer = csv.writer(csvFile)
        writer.writerow([eventId, timestamp, camNumber, className, smallImageRelativePath, fullImageRelativePath])

    event = {
        "id": eventId,
        "timestamp": timestamp,
        "cam": camNumber,
        "class": className,
        "smallImage": smallImageRelativePath,
        "fullImage": fullImageRelativePath,
        "image": smallImageRelativePath,
        "message": f"{className.upper()} DETECTED — CAM {camNumber}",
    }
    with stateLock:
        monitorState["events"].insert(0, event)
        del monitorState["events"][eventHistoryLimit:]
        monitorState["latestEvent"] = event
        stats = monitorState["stats"]
        if className == "person":
            stats["totalPersonEvents"] += 1
        elif className == "dog":
            stats["totalDogEvents"] += 1
        statsSnapshot = dict(stats)
    saveStats(statsSnapshot)

    print(f"[ALERT] {event['message']} [ID {eventId}] at {timestamp}", flush=True)
    if className == "person":
        threading.Thread(target=callEndpoint, args=(event,), daemon=True).start()



def saveStats(stats):
    tempPath = statsPath.with_suffix(".tmp")
    try:
        tempPath.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        tempPath.replace(statsPath)
    except OSError as error:
        print(f"[STATS] Could not save accumulated statistics: {error}", flush=True)


def updateDetectionStats(camNumber, detections):
    peopleCount = len(detections["person"])
    objectsCount = sum(len(items) for items in detections.values())
    changed = False
    with stateLock:
        stats = monitorState["stats"]
        camKey = str(camNumber)
        if peopleCount > stats["maxPeopleByCamera"].get(camKey, 0):
            stats["maxPeopleByCamera"][camKey] = peopleCount
            changed = True
        if objectsCount > stats["maxObjectsByCamera"].get(camKey, 0):
            stats["maxObjectsByCamera"][camKey] = objectsCount
            changed = True
        if peopleCount > stats["maxPeopleAnyCamera"]:
            stats["maxPeopleAnyCamera"] = peopleCount
            stats["maxPeopleCamera"] = camNumber
            changed = True
        if objectsCount > stats["maxObjectsAnyCamera"]:
            stats["maxObjectsAnyCamera"] = objectsCount
            stats["maxObjectsCamera"] = camNumber
            changed = True
        statsSnapshot = dict(stats) if changed else None
    if statsSnapshot is not None:
        saveStats(statsSnapshot)


def initializeGasCsv():
    if not gasCsvPath.exists() or gasCsvPath.stat().st_size == 0:
        with gasCsvPath.open("w", newline="", encoding="utf-8") as csvFile:
            writer = csv.writer(csvFile)
            writer.writerow(["timestamp", "status", "coPpm", "no2Ppm", "oxRaw", "redRaw", "oxRatio", "redRatio", "hazard"])


def sendGasHazard(gasName, valuePpm, thresholdPpm, timestamp):
    if not endpointUrl:
        return
    payload = json.dumps({
        "type": "gas_hazard",
        "sensor": "DFRobot SEN0377 MiCS-4514",
        "gas": gasName,
        "valuePpm": valuePpm,
        "thresholdPpm": thresholdPpm,
        "timestamp": timestamp,
        "i2cBus": gasI2cBus,
        "i2cAddress": f"0x{gasI2cAddress:02X}",
    }).encode("utf-8")
    request = urllib.request.Request(
        endpointUrl,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=endpointTimeout) as response:
            print(f"[GAS ENDPOINT] {gasName} hazard returned HTTP {response.status}", flush=True)
    except Exception as error:
        print(f"[GAS ENDPOINT] {gasName} hazard failed: {error}", flush=True)


def gasMonitorLoop():
    with stateLock:
        monitorState["gas"].update({"status": "calibrating", "message": "Waiting for calibration"})

    try:
        if not gasDriverPath.is_dir():
            raise FileNotFoundError(f"DFRobot driver not found: {gasDriverPath}")
        sys.path.insert(0, str(gasDriverPath))
        from DFRobot_MICS import (
            DFRobot_MICS_I2C,
            MICS_ADDRESS_0,
            SLEEP_MODE,
            CO,
            NO2,
        )

        sensor = DFRobot_MICS_I2C(gasI2cBus, gasI2cAddress)
        try:
            if sensor.get_power_mode() == SLEEP_MODE:
                sensor.wakeup_mode()
            print("[GAS] SEN0377 detected. Calibration running in background (about 3 minutes).", flush=True)
            # The vendor calibration blocks, so it runs only inside this dedicated thread.
            sensor.warm_up_time(3)
            with stateLock:
                monitorState["gas"].update({"status": "ready", "message": "Calibration complete"})
            initializeGasCsv()

            while True:
                sensorData = sensor.get_mics_data()
                oxRaw = float(sensorData[0])
                redRaw = float(sensorData[1])
                oxBaseline = float(sensor._DFRobot_MICS__r0_ox)
                redBaseline = float(sensor._DFRobot_MICS__r0_red)
                oxRatio = oxRaw / oxBaseline if oxBaseline else None
                redRatio = redRaw / redBaseline if redBaseline else None
                coValue = float(sensor.get_gas_ppm(CO))
                no2Value = float(sensor.get_gas_ppm(NO2))
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

                coHazard = coHazardThresholdPpm is not None and coValue >= coHazardThresholdPpm
                no2Hazard = no2HazardThresholdPpm is not None and no2Value >= no2HazardThresholdPpm
                gasHazard = coHazard or no2Hazard

                gasData = {
                    "status": "ready",
                    "message": "Sensor readings available",
                    "coPpm": coValue,
                    "no2Ppm": no2Value,
                    "oxRaw": oxRaw,
                    "redRaw": redRaw,
                    "oxRatio": oxRatio,
                    "redRatio": redRatio,
                    "updated": timestamp,
                    "hazard": gasHazard,
                }
                with stateLock:
                    monitorState["gas"].update(gasData)

                with gasCsvPath.open("a", newline="", encoding="utf-8") as csvFile:
                    writer = csv.writer(csvFile)
                    writer.writerow([timestamp, "ready", coValue, no2Value, oxRaw, redRaw,
                                     oxRatio, redRatio, gasHazard])

                for gasName, gasValue, thresholdValue, isHazard in (
                    ("CO", coValue, coHazardThresholdPpm, coHazard),
                    ("NO2", no2Value, no2HazardThresholdPpm, no2Hazard),
                ):
                    if isHazard and not gasHazardStates[gasName]:
                        threading.Thread(target=sendGasHazard,
                                         args=(gasName, gasValue, thresholdValue, timestamp),
                                         daemon=True).start()
                        print(f"[GAS ALERT] {gasName} {gasValue:.2f} ppm at {timestamp}", flush=True)
                    gasHazardStates[gasName] = isHazard

                time.sleep(gasPollInterval)
        finally:
            sensor.i2cbus.close()
    except Exception as error:
        with stateLock:
            monitorState["gas"].update({"status": "unavailable", "message": str(error)})
        print(f"[GAS] Sensor unavailable: {error}", flush=True)


def captureFrame(url):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-rtsp_transport", "tcp", "-i", url,
        "-map", "0:v:0", "-frames:v", "1", "-q:v", "3",
        "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1",
    ]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=captureTimeout, check=False)
        if result.returncode != 0 or not result.stdout:
            errorText = result.stderr.decode("utf-8", errors="replace").strip()
            print(f"[CAMERA] Capture failed: {errorText}", flush=True)
            return None
        imageArray = np.frombuffer(result.stdout, dtype=np.uint8)
        return cv2.imdecode(imageArray, cv2.IMREAD_COLOR)
    except subprocess.TimeoutExpired:
        print(f"[CAMERA] Capture timeout: {url}", flush=True)
        return None
    except Exception as error:
        print(f"[CAMERA] Capture error: {error}", flush=True)
        return None


def encodeFrame(frame):
    height, width = frame.shape[:2]
    if width > imageWidth:
        newHeight = int(height * imageWidth / width)
        frame = cv2.resize(frame, (imageWidth, newHeight), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return encoded.tobytes() if ok else None


def analyzeFrame(model, frame, camNumber):
    results = model.predict(source=frame, classes=list(classNames.keys()),
                            conf=confidenceThreshold, verbose=False)
    result = results[0]
    detections = {className: [] for className in classNames.values()}
    if result.boxes is not None:
        for box in result.boxes:
            classId = int(box.cls[0].cpu().item())
            className = classNames.get(classId)
            if className is None:
                continue
            coordinates = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0].cpu().item())
            x1, y1, x2, y2 = coordinates.tolist()
            detections[className].append(confidence)
            boxColor = (102, 255, 51) if className == "person" else (255, 176, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), boxColor, 2)
            label = f"{className.upper()} {confidence * 100:.0f}%"
            cv2.putText(frame, label, (x1, max(y1 - 9, 18)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, boxColor, 2, cv2.LINE_AA)

    for className in classNames.values():
        currentState = objectStates[camNumber][className]
        hasObject = bool(detections[className])
        if hasObject:
            if not currentState["active"]:
                recordDetection(camNumber, className, frame.copy())
            currentState["active"] = True
            currentState["missStreak"] = 0
        elif currentState["active"]:
            currentState["missStreak"] += 1
            if currentState["missStreak"] >= 2:
                currentState["active"] = False
                currentState["missStreak"] = 0
    return frame, detections


def monitorLoop(model):
    executor = ThreadPoolExecutor(max_workers=4)
    with stateLock:
        monitorState["running"] = True
        monitorState["modelReady"] = True
        monitorState["modelName"] = "YOLO11n"
        monitorState["error"] = None
    try:
        while True:
            cycleStart = time.monotonic()
            with stateLock:
                cameraSelection = list(activeCameraNumbers)
                cameraUrls = cameraGroups[activeCameraGroup]
            futures = {camNumber: executor.submit(captureFrame, cameraUrls[camNumber])
                       for camNumber in cameraSelection}
            for camNumber, future in futures.items():
                frame = future.result()
                if frame is None:
                    with stateLock:
                        cameraState = monitorState["cameras"].setdefault(camNumber, {})
                        cameraState.update({"online": False, "person": False, "dog": False,
                                            "detections": 0, "updated": datetime.now().astimezone().isoformat(timespec="seconds")})
                    continue
                try:
                    annotatedFrame, detections = analyzeFrame(model, frame, camNumber)
                    updateDetectionStats(camNumber, detections)
                    imageBytes = encodeFrame(annotatedFrame)
                    with stateLock:
                        cameraState = monitorState["cameras"].setdefault(camNumber, {})
                        cameraState.update({"online": True, "person": bool(detections["person"]),
                                            "dog": bool(detections["dog"]),
                                            "detections": sum(len(items) for items in detections.values()),
                                            "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
                                            "image": imageBytes, "version": time.time_ns()})
                except Exception as error:
                    print(f"[YOLO] CAM {camNumber}: {error}", flush=True)
                    with stateLock:
                        monitorState["cameras"].setdefault(camNumber, {}).update({"online": True, "error": str(error)})
            with stateLock:
                monitorState["lastCycle"] = datetime.now().astimezone().isoformat(timespec="seconds")
                monitorState["error"] = None
            time.sleep(max(0, captureInterval - (time.monotonic() - cycleStart)))
    except Exception as error:
        with stateLock:
            monitorState["error"] = str(error)
        print(f"[MONITOR] Fatal error: {error}", flush=True)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        with stateLock:
            monitorState["running"] = False


@app.get("/")
def index():
    return send_from_directory(baseDir, "retro.html")


@app.get("/api/state")
def getState():
    with stateLock:
        cameras = {}
        for camNumber in range(8):
            cameraState = monitorState["cameras"].get(camNumber, {})
            cameras[str(camNumber)] = {"online": cameraState.get("online", False),
                                       "person": cameraState.get("person", False),
                                       "dog": cameraState.get("dog", False),
                                       "detections": cameraState.get("detections", 0),
                                       "updated": cameraState.get("updated"),
                                       "version": cameraState.get("version", 0)}
        diskUsage = shutil.disk_usage(baseDir)
        responseData = {"running": monitorState["running"], "modelReady": monitorState["modelReady"],
                        "modelName": monitorState["modelName"], "lastCycle": monitorState["lastCycle"],
                        "cameras": cameras, "events": list(monitorState["events"]),
                        "latestEvent": monitorState["latestEvent"], "stats": dict(monitorState["stats"]),
                        "error": monitorState["error"],
                        "captureInterval": captureInterval, "confidenceThreshold": confidenceThreshold,
                        "diskFreeBytes": diskUsage.free, "diskTotalBytes": diskUsage.total,
                        "gas": dict(monitorState["gas"]),
                        "weather": dict(monitorState["weather"]),
                        "news": dict(monitorState["news"]),
                        "activeCameraGroup": activeCameraGroup,
                        "activeCameraNumbers": list(activeCameraNumbers) }
    return jsonify(responseData)


@app.post("/api/camera-group/<int:groupNumber>")
def setCameraGroup(groupNumber):
    global activeCameraGroup, activeCameraNumbers
    if groupNumber not in cameraGroups:
        return jsonify({"error": "Camera group must be 0 or 1"}), 400
    with stateLock:
        activeCameraGroup = groupNumber
        activeCameraNumbers = list(cameraGroups[groupNumber])
        for camNumber in activeCameraNumbers:
            monitorState["cameras"].setdefault(camNumber, {}).update({
                "online": False, "person": False, "dog": False,
                "detections": 0, "version": 0,
            })
    return jsonify({"activeCameraGroup": activeCameraGroup,
                    "activeCameraNumbers": activeCameraNumbers})


@app.get("/snapshot/<int:camNumber>.jpg")
def getSnapshot(camNumber):
    with stateLock:
        imageBytes = monitorState["cameras"].get(camNumber, {}).get("image")
    if not imageBytes:
        return Response("Snapshot unavailable", status=404, mimetype="text/plain")
    return Response(imageBytes, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/detection-image/<int:eventId>_<imageType>.jpg")
def getDetectionImage(eventId, imageType):
    if imageType not in ("small", "full"):
        return Response("Invalid image type", status=404)
    imagePath = imageDir / f"{eventId}_{imageType}.jpg"
    if imageType == "small" and not imagePath.is_file():
        legacyPath = imageDir / f"{eventId}.jpg"
        if legacyPath.is_file():
            imagePath = legacyPath
    if not imagePath.is_file():
        return Response("Detection image unavailable", status=404, mimetype="text/plain")
    return Response(imagePath.read_bytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def fetchWeather():
    request = urllib.request.Request(weatherUrl, headers={"User-Agent": "ElProyectoPaloma/1.0"})
    with urllib.request.urlopen(request, timeout=15) as response:
        weatherData = json.loads(response.read().decode("utf-8"))
    currentData = weatherData.get("current", {})
    hourlyData = weatherData.get("hourly", {})
    probability = None
    hourlyTimes = hourlyData.get("time", [])
    probabilityValues = hourlyData.get("precipitation_probability", [])
    currentTime = currentData.get("time")
    if currentTime in hourlyTimes:
        timeIndex = hourlyTimes.index(currentTime)
        if timeIndex < len(probabilityValues):
            probability = probabilityValues[timeIndex]
    return {
        "temperature": currentData.get("temperature_2m"),
        "rain": currentData.get("rain"),
        "precipitation": currentData.get("precipitation"),
        "precipitationProbability": probability,
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "error": None,
    }


def fetchLatestNews():
    request = urllib.request.Request(newsFeedUrl, headers={"User-Agent": "ElProyectoPaloma/1.0"})
    with urllib.request.urlopen(request, timeout=15) as response:
        feedBytes = response.read()
    root = ET.fromstring(feedBytes)
    item = root.find("./channel/item")
    if item is None:
        raise ValueError("Clarín RSS contains no news items")
    title = item.findtext("title")
    link = item.findtext("link")
    published = item.findtext("pubDate")
    if not title or not link:
        raise ValueError("Clarín RSS item is missing its title or link")
    return {
        "title": title.strip(),
        "link": link.strip(),
        "published": published,
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "error": None,
    }


def widgetRefreshLoop():
    while True:
        try:
            weatherData = fetchWeather()
            with stateLock:
                monitorState["weather"].update(weatherData)
        except Exception as error:
            with stateLock:
                monitorState["weather"]["error"] = str(error)
            print(f"[WEATHER] Update failed: {error}", flush=True)

        try:
            newsData = fetchLatestNews()
            with stateLock:
                monitorState["news"].update(newsData)
        except Exception as error:
            with stateLock:
                monitorState["news"]["error"] = str(error)
            print(f"[NEWS] Update failed: {error}", flush=True)

        time.sleep(widgetRefreshInterval)


def main():
    global captureInterval, confidenceThreshold
    parser = argparse.ArgumentParser(description="El proyecto Paloma - local camera and gas monitor")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument("--confidence", type=float, default=0.45)
    args = parser.parse_args()
    captureInterval = max(1, args.interval)
    confidenceThreshold = min(max(args.confidence, 0.05), 0.99)
    if len(camsToCallEndpoint) != 8 or any(bit not in "01" for bit in camsToCallEndpoint):
        raise ValueError("camsToCallEndpoint must contain exactly eight 0/1 characters")
    initializeCsv()
    print(f"[SYSTEM] Loading local YOLO model: {args.model}", flush=True)
    model = YOLO(args.model)
    print("[SYSTEM] YOLO model loaded. Starting camera monitor.", flush=True)
    print(f"[SYSTEM] CSV event log: {csvPath}", flush=True)
    print(f"[SYSTEM] Detection images: {imageDir}", flush=True)
    print(f"[SYSTEM] Capture interval: {captureInterval}s", flush=True)
    print(f"[SYSTEM] Endpoint: {'configured' if endpointUrl else 'disabled'}; camera mask: {camsToCallEndpoint}", flush=True)
    print(f"[SYSTEM] Gas sensor: {'enabled' if gasEnabled else 'disabled'}; I2C bus {gasI2cBus}, address 0x{gasI2cAddress:02X}", flush=True)
    monitorThread = threading.Thread(target=monitorLoop, args=(model,), daemon=True)
    monitorThread.start()
    if gasEnabled:
        gasThread = threading.Thread(target=gasMonitorLoop, daemon=True)
        gasThread.start()
    widgetThread = threading.Thread(target=widgetRefreshLoop, daemon=True)
    widgetThread.start()
    app.run(host="0.0.0.0", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
