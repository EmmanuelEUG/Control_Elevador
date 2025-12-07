import sys
import time
import cv2
import mediapipe as mp

# PyQt5 GUI
from PyQt5 import QtCore, QtGui, QtWidgets

# Comunicación serial (opcional)
try:
    import serial
    from serial import SerialException
except Exception:
    serial = None
    SerialException = Exception

# Reconocimiento de voz (opcional)
try:
    import speech_recognition as sr
except Exception:
    sr = None

# Síntesis de voz (opcional)
try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

# Ajustes serial (ajusta SERIAL_PORT según tu sistema)
SERIAL_PORT = "COM3"
BAUDRATE = 9600

def abrir_puerto():
    if not serial:
        return None
    try:
        s = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
        print(f"Puerto serial abierto: {SERIAL_PORT} @ {BAUDRATE}bps")
        return s
    except Exception as e:
        print(f"No se pudo abrir el puerto serial {SERIAL_PORT}: {e}")
        return None

ser = abrir_puerto()

def enviar_valor_serial(valor):
    """
    Envía un solo carácter por el puerto serial si está disponible.
    No lanza excepción hacia la UI: si falla, deja `ser` en None.
    """
    global ser
    if not ser:
        print("Serial no disponible, omitiendo envío:", valor)
        return
    try:
        ser.write(f"{valor}".encode())
        ser.flush()
        print(f"Enviado por serial: {valor}")
    except (SerialException, Exception) as e:
        try:
            if ser and getattr(ser, "is_open", False):
                ser.close()
        except Exception:
            pass
        ser = None
        print(f"Error en puerto serial. Se deshabilita envío serial: {e}")


def list_microphones():
    """
    Devuelve lista de tuplas (index, name) de micrófonos detectados por speech_recognition.
    Si sr no está disponible devuelve lista vacía.
    """
    if sr is None:
        return []
    try:
        names = sr.Microphone.list_microphone_names()
    except Exception:
        return []
    return list(enumerate(names))


# Worker de síntesis de voz (TTS) - anuncio en thread separado
class TTSWorker(QtCore.QThread):
    tts_finished = QtCore.pyqtSignal()

    def __init__(self, text, language="es", parent=None):
        super().__init__(parent)
        self.text = text
        self.language = language
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        if not TTS_AVAILABLE or not self._running:
            return
        
        try:
            engine = pyttsx3.init()
            # Configurar velocidad y volumen
            engine.setProperty('rate', 150)  # velocidad de palabras por minuto
            engine.setProperty('volume', 0.9)  # volumen (0.0 a 1.0)
            
            # Intentar seleccionar voz en español si está disponible
            voices = engine.getProperty('voices')
            spanish_voice = None
            for voice in voices:
                if 'spanish' in voice.languages or 'es' in voice.id.lower():
                    spanish_voice = voice.id
                    break
            
            if spanish_voice and self.language == "es":
                engine.setProperty('voice', spanish_voice)
            
            # Reproducir síntesis
            engine.say(self.text)
            engine.runAndWait()
            
            # Limpiar
            engine.stop()
            self.tts_finished.emit()
        except Exception as e:
            print(f"Error TTS: {e}")


# Hilo lector de serial para leer booleanos enviados por el Arduino
class SerialReader(QtCore.QThread):
    gas_bool = QtCore.pyqtSignal(object)  # True/False/None

    def __init__(self, serial_port, parent=None):
        super().__init__(parent)
        self.serial_port = serial_port
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        true_set = {"1", "true", "t", "on", "yes"}
        false_set = {"0", "false", "f", "off", "no"}
        while self._running:
            try:
                if not self.serial_port:
                    time.sleep(0.5)
                    continue
                raw = self.serial_port.readline()
                if not raw:
                    continue
                try:
                    line = raw.decode('utf-8', errors='ignore').strip()
                except Exception:
                    line = str(raw).strip()
                if not line:
                    continue
                token = line.lower()
                parsed = None
                for part in token.replace(",", " ").split():
                    if part in true_set:
                        parsed = True
                        break
                    if part in false_set:
                        parsed = False
                        break
                self.gas_bool.emit(parsed)
            except Exception:
                try:
                    if self.serial_port and getattr(self.serial_port, "is_open", False):
                        self.serial_port.close()
                except Exception:
                    pass
                self.serial_port = None
                time.sleep(1)


# Worker de vídeo: captura, detecta y emite frames y conteo de dedos de la mano más cercana
class VideoWorker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    detection = QtCore.pyqtSignal(bool, int)  # (hand_present, dedos_levantados)

    def __init__(self, camera_index=0, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self._running = True
        self._enabled = True

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.cap = cv2.VideoCapture(self.camera_index)
        self.puntas_dedos = [8, 12, 16, 20]

    def stop(self):
        self._running = False

    def run(self):
        while self._running and self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(image_rgb)

            hand_present = False
            dedos_levantados = 0

            if results.multi_hand_landmarks:
                hand_present = True
                closest_hand = None
                closest_z = None
                for hand_landmarks in results.multi_hand_landmarks:
                    z_wrist = hand_landmarks.landmark[0].z
                    if (closest_z is None) or (z_wrist < closest_z):
                        closest_z = z_wrist
                        closest_hand = hand_landmarks

                for hand_landmarks in results.multi_hand_landmarks:
                    color = (0, 255, 0) if hand_landmarks is closest_hand else (150, 150, 150)
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                                                self.mp_draw.DrawingSpec(color=color, thickness=2, circle_radius=2),
                                                self.mp_draw.DrawingSpec(color=color, thickness=2))

                puntos = []
                for id, lm in enumerate(closest_hand.landmark):
                    h, w, c = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    puntos.append((cx, cy))
                if puntos:
                    if puntos[4][0] < puntos[3][0]:
                        dedos_levantados += 1
                    for punta in self.puntas_dedos:
                        if puntos[punta][1] < puntos[punta - 2][1]:
                            dedos_levantados += 1

            self.detection.emit(hand_present, dedos_levantados)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QtGui.QImage(rgb_frame.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
            scaled = qt_image.scaled(640, 480, QtCore.Qt.KeepAspectRatio)
            self.frame_ready.emit(scaled)

            time.sleep(0.01)

        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        self.hands.close()


# Worker de voz: escucha micrófono y emite comandos; además emite actividad del micrófono
class VoiceWorker(QtCore.QThread):
    voice_command = QtCore.pyqtSignal(object, str)  # (value:int or None, raw_text:str)
    mic_activity = QtCore.pyqtSignal(bool)         # True while listening/processing audio

    def __init__(self, mic_index=None, languages=None, parent=None):
        super().__init__(parent)
        self._running = True
        self._enabled = True
        self.mic_index = mic_index
        # Prioridad de idiomas: por defecto primero español, luego inglés
        self.languages = languages or ("es-ES", "en-US")
        # calibración / ajustes
        self.calibrate_duration = 1.0
        self.recalibrate_every = 20
        self._listen_count = 0
        # sensibilidad de detección de fin de frase
        self.pause_threshold = 0.9

    def stop(self):
        self._running = False

    def _parse_command(self, txt):
        """
        Devuelve 1/2 o None según contenido textual.
        Soporta variantes en español e inglés, dígitos y patrones incompletos.
        Maneja casos donde "two" se omite o se pronuncia mal.
        """
        if not txt:
            return None
        
        t = txt.lower().strip()
        
        # ===== PISO 1 / FLOOR 1 =====
        # búsqueda directa: "1", "uno", "primer", "piso 1", etc.
        if any(k in t for k in ("1 ", " 1", "uno", "primer", "piso 1", "piso uno", 
                                "first", " one ", "one ", " one", "floor one", "floor 1", 
                                "move to floor one", "move to 1", "go to 1", "go to one")):
            return 1
        
        # ===== PISO 2 / FLOOR 2 =====
        # búsqueda directa: "2", "dos", "segundo", "piso 2", etc.
        if any(k in t for k in ("2 ", " 2", "dos", "segundo", "piso 2", "piso dos", 
                                "second", " two ", "two ", " two", "floor two", "floor 2", 
                                "move to floor two", "move to 2", "go to 2", "go to two")):
            return 2
        
        # ===== CONTEXTO ESPAÑOL =====
        # "ir al..." o "subir/bajar" sin número explícito
        if any(k in t for k in ("ir al primer", "ir al piso 1", "ir al uno", 
                                "subir", "arriba", "suba", "sube", "ir arriba")):
            return 1
        if any(k in t for k in ("ir al segundo", "ir al piso 2", "ir al dos", 
                                "bajar", "abajo", "baja", "baje", "ir abajo")):
            return 2
        
        # ===== CONTEXTO INGLÉS =====
        # Fallback: si detecta "floor" pero no número, asumir contexto
        if "floor" in t or "move to" in t or "go to" in t:
            # búsqueda más laxa de "two" (tolera mala pronunciación)
            if any(k in t for k in ("two", "2", "second", "go up", "move up", "up")):
                return 2
            # búsqueda de "one" (tolera mala pronunciación)
            if any(k in t for k in ("one", "1", "first", "go down", "move down", "down")):
                return 1
        
        return None

    def run(self):
        if sr is None:
            return

        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = self.pause_threshold

        # abrir micrófono (si se especificó index)
        try:
            if self.mic_index is None:
                mic = sr.Microphone()
            else:
                mic = sr.Microphone(device_index=self.mic_index)
        except Exception as e:
            print("Micrófono no disponible:", e)
            return

        # calibración inicial
        try:
            with mic as source:
                try:
                    recognizer.adjust_for_ambient_noise(source, duration=self.calibrate_duration)
                    print("VoiceWorker: calibrado ruido ambiente inicial")
                except Exception:
                    pass
        except Exception:
            pass

        while self._running:
            if not self._enabled:
                time.sleep(0.2)
                continue

            try:
                with mic as source:
                    # indicamos actividad de mic para UI
                    try:
                        self.mic_activity.emit(True)
                    except Exception:
                        pass
                    # escuchar hasta fin de frase (controlado por pause_threshold)
                    audio = recognizer.listen(source)  # sin timeout ni phrase_time_limit
                    try:
                        self.mic_activity.emit(False)
                    except Exception:
                        pass

                best_transcript = None
                best_conf = -1.0

                # Intentar obtener alternativas con confidencias para ambos idiomas
                for lang in self.languages:
                    try:
                        result = recognizer.recognize_google(audio, language=lang, show_all=True)
                        if not result:
                            continue
                        # Google puede devolver dict con 'alternative'
                        if isinstance(result, dict):
                            alts = result.get("alternative", [])
                            if not alts:
                                continue
                            top = alts[0]
                            transcript = top.get("transcript", "").strip()
                            conf = float(top.get("confidence", 0.0))
                        else:
                            # a veces viene como string sin confidencias
                            transcript = str(result).strip()
                            conf = 0.0
                        if transcript and conf >= best_conf:
                            best_conf = conf
                            best_transcript = transcript
                    except sr.UnknownValueError:
                        continue
                    except sr.RequestError as e:
                        # fallo de red/API; informar y salir temporalmente del bucle de idiomas
                        print("VoiceWorker request error:", e)
                        best_transcript = None
                        best_conf = -1.0
                        break

                # Si no se obtuvo nada con show_all, intentar reconocimiento normal por idiomas (fallback)
                if not best_transcript:
                    for lang in self.languages:
                        try:
                            txt = recognizer.recognize_google(audio, language=lang)
                            if txt:
                                best_transcript = txt.strip()
                                break
                        except sr.UnknownValueError:
                            continue
                        except sr.RequestError as e:
                            print("VoiceWorker request error (fallback):", e)
                            break

                if not best_transcript:
                    # nada reconocido
                    self._listen_count += 1
                    # recalibrar periódicamente
                    if self.recalibrate_every and (self._listen_count % self.recalibrate_every) == 0:
                        try:
                            with mic as source:
                                recognizer.adjust_for_ambient_noise(source, duration=0.8)
                                print("VoiceWorker: recalibrado ruido ambiente")
                        except Exception:
                            pass
                    continue

                txt = best_transcript
                value = self._parse_command(txt)

                # emitir resultado a la UI
                try:
                    self.voice_command.emit(value, txt)
                except Exception:
                    pass

                self._listen_count += 1
                # recalibración periódica para adaptarse a cambios de ruido
                if self.recalibrate_every and (self._listen_count % self.recalibrate_every) == 0:
                    try:
                        with mic as source:
                            recognizer.adjust_for_ambient_noise(source, duration=0.8)
                            print("VoiceWorker: recalibrado ruido ambiente")
                    except Exception:
                        pass

                # pequeño descanso para evitar uso CPU excesivo
                time.sleep(0.15)

            except Exception as e:
                print("Error VoiceWorker:", e)
                try:
                    self.mic_activity.emit(False)
                except Exception:
                    pass
                time.sleep(0.5)


# Interfaz principal con botones y visualizador de cámara
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Detector de Dedos - Control")
        self.setGeometry(200, 100, 980, 680)
        self.setStyleSheet("background-color: #1e1e1e; color: #e6e6e6;")

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        h = QtWidgets.QHBoxLayout(central)

        # Panel izquierdo: botones y estado
        left = QtWidgets.QFrame()
        left.setFixedWidth(320)
        left.setStyleSheet("QFrame { background: #2b2b2b; border-radius: 10px; }")
        left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(18, 18, 18, 18)
        left_layout.setSpacing(12)

        title = QtWidgets.QLabel("Controles")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #ffffff;")
        left_layout.addWidget(title)

        btn_style = """
            QPushButton {
                background: qlineargradient(x1:0 y1:0, x2:1 y2:0, stop:0 #4b9eff, stop:1 #2b6cff);
                border-radius: 8px;
                padding: 12px;
                font-size: 14px;
                color: white;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0 y1:0, x2:1 y2:0, stop:0 #66b8ff, stop:1 #3a82ff);
            }
        """

        # Solo pisos (puerta eliminada)
        self.btn_subir = QtWidgets.QPushButton("Subir (2)")
        self.btn_subir.setStyleSheet(btn_style)
        left_layout.addWidget(self.btn_subir)

        self.btn_bajar = QtWidgets.QPushButton("Bajar (1)")
        self.btn_bajar.setStyleSheet(btn_style)
        left_layout.addWidget(self.btn_bajar)

        # Botones para apagar/encender micrófono y cámara
        btn_toggle_style = """
            QPushButton {
                background: qlineargradient(x1:0 y1:0, x2:1 y2:0, stop:0 #ff6b6b, stop:1 #c92a2a);
                border-radius: 8px;
                padding: 10px;
                font-size: 12px;
                color: white;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0 y1:0, x2:1 y2:0, stop:0 #ff8787, stop:1 #e03131);
            }
        """

        self.btn_toggle_mic = QtWidgets.QPushButton("Apagar Micrófono")
        self.btn_toggle_mic.setStyleSheet(btn_toggle_style)
        left_layout.addWidget(self.btn_toggle_mic)

        self.btn_toggle_camera = QtWidgets.QPushButton("Apagar Cámara")
        self.btn_toggle_camera.setStyleSheet(btn_toggle_style)
        left_layout.addWidget(self.btn_toggle_camera)

        # Indicador de actividad de micrófono (animación)
        self.mic_indicator = QtWidgets.QLabel()
        self.mic_indicator.setFixedSize(48, 48)
        self.mic_indicator.setStyleSheet("""
            QLabel { background: #444; border-radius: 24px; }
        """)
        left_layout.addWidget(QtWidgets.QLabel("Micrófono (voz por defecto):"))
        left_layout.addWidget(self.mic_indicator)

        # Estado / log de la última acción y último comando de voz
        self.status_label = QtWidgets.QLabel("Última acción: ninguna")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 13px; color: #cfcfcf;")
        left_layout.addWidget(self.status_label)

        self.voice_label = QtWidgets.QLabel("Voz: activa (por defecto)")
        self.voice_label.setStyleSheet("font-size: 12px; color: #d0d0d0;")
        left_layout.addWidget(self.voice_label)

        left_layout.addStretch(1)

        # Panel derecho: cámara y mensajes grandes
        right = QtWidgets.QFrame()
        right.setStyleSheet("QFrame { background: #121212; border-radius: 10px; }")
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(12, 12, 12, 12)

        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background: black; border-radius: 8px;")
        right_layout.addWidget(self.video_label, alignment=QtCore.Qt.AlignCenter)

        self.message_label = QtWidgets.QLabel("", alignment=QtCore.Qt.AlignCenter)
        self.message_label.setFixedHeight(36)
        self.message_label.setStyleSheet("font-size: 16px; color: #aef0a3;")
        right_layout.addWidget(self.message_label)

        # Etiqueta de alerta de gas (oculta por defecto)
        self.gas_alert_label = QtWidgets.QLabel("", alignment=QtCore.Qt.AlignCenter)
        self.gas_alert_label.setFixedHeight(60)
        self.gas_alert_label.setWordWrap(True)
        self.gas_alert_label.setStyleSheet(
            "background: rgba(200,0,0,0.95); color: white; font-weight: bold; font-size: 16px; border-radius: 8px;"
        )
        self.gas_alert_label.hide()
        right_layout.addWidget(self.gas_alert_label)

        h.addWidget(left)
        h.addWidget(right)

        # Conexiones botones -> envío inmediato (acción manual)
        self.btn_subir.clicked.connect(lambda: self.manual_send(2, "moviendo al segundo piso"))
        self.btn_bajar.clicked.connect(lambda: self.manual_send(1, "moviendo al primer piso"))

        # Worker de vídeo
        self.worker = VideoWorker(camera_index=0)
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.detection.connect(self.on_detection)
        self.worker.start()

        # Lector serial para leer booleanos del Arduino
        if ser:
            self.serial_reader = SerialReader(ser)
            self.serial_reader.gas_bool.connect(self.on_gas_bool)
            self.serial_reader.start()
        else:
            self.serial_reader = None

        # Worker de voz: activo por defecto
        self.voice_worker = None
        if sr is not None:
            self.voice_worker = VoiceWorker()
            self.voice_worker.voice_command.connect(self.on_voice_command)
            self.voice_worker.mic_activity.connect(self.on_mic_activity)
            self.voice_worker.start()
            self.voice_label.setText("Voz: activa (escuchando)")

        # Animación de micrófono (opacidad pulsante)
        self.mic_effect = QtWidgets.QGraphicsOpacityEffect(self.mic_indicator)
        self.mic_indicator.setGraphicsEffect(self.mic_effect)
        self.mic_anim = QtCore.QPropertyAnimation(self.mic_effect, b"opacity", self)
        self.mic_anim.setDuration(700)
        self.mic_anim.setStartValue(0.35)
        self.mic_anim.setEndValue(1.0)
        self.mic_anim.setLoopCount(-1)  # repetir hasta que se pare

        # Debounce / temporizador de 1.5s
        self.debounce_timer = QtCore.QTimer(self)
        self.debounce_timer.setSingleShot(True)
        self.debounce_timer.timeout.connect(self.on_debounce_timeout)
        self.debounce_interval_ms = 1500

        # Estados para el debounce y almacenamiento
        self.pending_value = None
        self.stored_value = None
        self.hand_present = False
        self.last_sent = None

        # TTS worker (síntesis de voz)
        self.tts_worker = None

        self._closing = False

        # Conectar botones de encendido/apagado de micrófono y cámara
        self.btn_toggle_mic.clicked.connect(self.toggle_mic)
        self.btn_toggle_camera.clicked.connect(self.toggle_camera)

        # Estado inicial de botones
        self.mic_enabled = True
        self.camera_enabled = True

        # Actualizar texto de los botones
        self.update_mic_button()
        self.update_camera_button()

    @QtCore.pyqtSlot(QtGui.QImage)
    def update_frame(self, qimage):
        self.video_label.setPixmap(QtGui.QPixmap.fromImage(qimage))

    @QtCore.pyqtSlot(bool, int)
    def on_detection(self, hand_present, dedos):
        if not hand_present:
            if self.hand_present:
                self.last_sent = None
            self.hand_present = False
            self.pending_value = None
            if self.debounce_timer.isActive():
                self.debounce_timer.stop()
            self.message_label.setText("")
            return

        self.hand_present = True

        if dedos not in (1, 2):
            return

        if self.pending_value != dedos:
            self.pending_value = dedos
            if self.debounce_timer.isActive():
                self.debounce_timer.stop()
            self.debounce_timer.start(self.debounce_interval_ms)

        preview_text = "moviendo al primer piso" if dedos == 1 else "moviendo al segundo piso"
        self.message_label.setText(preview_text)

    def on_debounce_timeout(self):
        if not self.hand_present:
            return
        if self.pending_value is None:
            return

        self.stored_value = self.pending_value

        if self.stored_value in (1, 2):
            if self.stored_value != self.last_sent:
                enviar_valor_serial(self.stored_value)
                self.last_sent = self.stored_value
                texto = "moviendo al primer piso" if self.stored_value == 1 else "moviendo al segundo piso"
                self.status_label.setText(f"Última acción: {texto}")
                self.message_label.setText(texto)
                # Reproducir anuncio de voz
                self.play_announcement(texto)

    def manual_send(self, value, texto):
        if value in (1, 2):
            enviar_valor_serial(value)
            self.last_sent = value
            self.stored_value = value
            self.status_label.setText(f"Acción manual: {texto}")
            self.message_label.setText(texto)
            # Reproducir anuncio de voz
            self.play_announcement(texto)

    def play_announcement(self, texto):
        """Reproduce anuncio de voz usando pyttsx3"""
        if not TTS_AVAILABLE:
            print("TTS no disponible")
            return
        
        # Parar worker anterior si está en ejecución
        try:
            if self.tts_worker and self.tts_worker.isRunning():
                self.tts_worker.stop()
                self.tts_worker.wait(500)
        except Exception:
            pass
        
        # Crear y arrancar nuevo worker de TTS
        self.tts_worker = TTSWorker(texto, language="es")
        self.tts_worker.start()

    @QtCore.pyqtSlot(object)
    def on_gas_bool(self, parsed_bool):
        if parsed_bool is None:
            return
        if parsed_bool is False:
            self.gas_alert_label.setText("ALERTA: Sensor de gas detectó algún gas.")
            self.gas_alert_label.show()
            self.status_label.setText("ALERTA: Gas detectado")
            # Anuncio de alerta
            self.play_announcement("Alerta: Se detectó gas. Evacuando.")
        else:
            self.gas_alert_label.hide()
            self.status_label.setText("Sensor gas: OK")

    # Recibe comandos desde el worker de voz
    @QtCore.pyqtSlot(object, str)
    def on_voice_command(self, value, raw_text):
        self.voice_label.setText(f"Voz: '{raw_text}'")
        if value in (1, 2):
            texto = "moviendo al primer piso" if value == 1 else "moviendo al segundo piso"
            self.manual_send(value, texto)

    # Mic activity: controla la animación del indicador
    @QtCore.pyqtSlot(bool)
    def on_mic_activity(self, active):
        if active:
            # cambiar color y arrancar animación
            self.mic_indicator.setStyleSheet("QLabel { background: #2ecc71; border-radius: 24px; }")
            if self.mic_anim.state() != QtCore.QAbstractAnimation.Running:
                self.mic_anim.start()
        else:
            # parar animación y volver a color inactivo
            if self.mic_anim.state() == QtCore.QAbstractAnimation.Running:
                self.mic_anim.stop()
            self.mic_effect.setOpacity(1.0)
            self.mic_indicator.setStyleSheet("QLabel { background: #444; border-radius: 24px; }")

    def closeEvent(self, event):
        if self._closing:
            return
        self._closing = True
        try:
            if self.worker:
                self.worker.stop()
                self.worker.wait(1000)
        except Exception:
            pass
        try:
            if hasattr(self, "serial_reader") and self.serial_reader:
                self.serial_reader.stop()
                self.serial_reader.wait(500)
        except Exception:
            pass    
        try:
            if hasattr(self, "voice_worker") and self.voice_worker:
                self.voice_worker.stop()
                self.voice_worker.wait(500)
        except Exception:
            pass
        try:
            if hasattr(self, "tts_worker") and self.tts_worker and self.tts_worker.isRunning():
                self.tts_worker.stop()
                self.tts_worker.wait(500)
        except Exception:
            pass
        try:
            if ser and getattr(ser, "is_open", False):
                ser.close()
        except Exception:
            pass
        event.accept()

    def toggle_mic(self):
        """Activar o desactivar el micrófono (voz)"""
        if self.voice_worker:
            self.voice_worker.stop()
            self.voice_worker.wait()
            self.voice_worker = None
            self.voice_label.setText("Voz: inactiva")
        else:
            if sr is not None:
                self.voice_worker = VoiceWorker()
                self.voice_worker.voice_command.connect(self.on_voice_command)
                self.voice_worker.mic_activity.connect(self.on_mic_activity)
                self.voice_worker.start()
                self.voice_label.setText("Voz: activa (escuchando)")

        self.mic_enabled = not self.mic_enabled
        self.update_mic_button()

    def toggle_camera(self):
        """Activar o desactivar la cámara"""
        if self.worker:
            self.worker.stop()
            self.worker.wait()
            self.worker = None
            self.video_label.clear()
        else:
            self.worker = VideoWorker(camera_index=0)
            self.worker.frame_ready.connect(self.update_frame)
            self.worker.detection.connect(self.on_detection)
            self.worker.start()

        self.camera_enabled = not self.camera_enabled
        self.update_camera_button()

    def update_mic_button(self):
        """Actualizar texto y estado del botón de micrófono"""
        if self.mic_enabled:
            self.btn_toggle_mic.setText("Apagar Micrófono")
            # Reproducir anuncio de voz de activación
            self.play_announcement("Micrófono activado")
        else:
            self.btn_toggle_mic.setText("Encender Micrófono")

    def update_camera_button(self):
        """Actualizar texto y estado del botón de cámara"""
        if self.camera_enabled:
            self.btn_toggle_camera.setText("Apagar Cámara")
        else:
            self.btn_toggle_camera.setText("Encender Cámara")

def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()