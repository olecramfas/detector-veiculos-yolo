import cv2
import yt_dlp
from ultralytics import YOLO
import csv
import time
import numpy as np

# URL
URL = "https://www.youtube.com/watch?v=SEU_VIDEO_AQUI"

def get_stream_url(url):
    ydl_opts = {"quiet": True, "no_warnings": True, "format": "best[ext=mp4]"}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return info["url"]

# Calcula a cor média da caixa do veículo
def get_vehicle_color(frame, box):
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    cropped_car = frame[y1:y2, x1:x2]
    avg_color = np.mean(cropped_car, axis=(0, 1))
    return tuple(map(int, avg_color))

# Interpreta a cor
def interpret_color(rgb):
    blue, green, red = rgb
    if red > blue and red > green:
        return "Vermelho"
    elif blue > red and blue > green:
        return "Azul"
    elif green > red and green > blue:
        return "Verde"
    elif red < 100 and green < 100 and blue < 100:
        return "Preto"
    else:
        return "Cor indefinida"

# Verifica se a stream está disponível
stream_url = get_stream_url(URL)
if not stream_url:
    print("Erro ao obter o stream da live.")
    exit()

# Abre o vídeo
cap = cv2.VideoCapture(stream_url)

# Carrega o modelo YOLOv8
model = YOLO("yolov8n.pt")

# Contagem e rastreamento
tracked_ids = set()  # IDs únicos de veículos rastreados
csv_file = 'detecao_veiculos.csv'

# Cabeçalho do CSV
try:
    with open(csv_file, mode='r'):
        pass
except FileNotFoundError:
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Timestamp', 'Total de Veículos Únicos', 'Cor dos Novos Veículos'])

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar o vídeo.")
        break

    # Rastreamento (ByteTrack)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml")

    new_vehicle_colors = []

    if results[0].boxes.id is not None:
        for box_id, box in zip(results[0].boxes.id.tolist(), results[0].boxes):
            label = results[0].names[int(box.cls[0])]
            confidence = box.conf[0].item()

            if label in ["car", "truck", "bus", "motorbike"]:
                # Se o ID é novo, conta como novo veículo único
                if box_id not in tracked_ids:
                    tracked_ids.add(box_id)
                    color = get_vehicle_color(frame, box)
                    color_name = interpret_color(color)
                    new_vehicle_colors.append(color_name)

                # Desenha o retângulo
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} ID:{box_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Mostra a contagem de veículos únicos
    cv2.putText(frame, f"Veículos únicos: {len(tracked_ids)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.imshow("Detecção de Veículos - Live YouTube", frame)

    # Salva no CSV somente se houver novos veículos únicos
    if new_vehicle_colors:
        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([timestamp, len(tracked_ids), ', '.join(new_vehicle_colors)])

    # Pressione 'q' para sair
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Finaliza
cap.release()
cv2.destroyAllWindows()
